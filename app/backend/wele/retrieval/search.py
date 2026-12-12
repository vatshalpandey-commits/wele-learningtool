"""Retrieval plans (M7, WF-04 section 4; query patterns of QDRANT_COLLECTION.md).

Hybrid fusion is one Query API call with four prefetch legs (dense and sparse, original language and English pivot),
each with the same filter and ``limit: 40``, fused with RRF. For an English question legs 3 and 4 reuse the
original-language vectors.

=============  =============================================================================================
Plan           Evidence
=============  =============================================================================================
point at t     (a) the records whose span contains t, marked PRIMARY; (b) hybrid in t ± 15 s, top 8. Time order
visual at t    the frame on screen at t (else the nearest within ± 15 s) as PRIMARY, plus the transcript chunk at t
range t1-t2    every record overlapping [t1, t2], ordered by start, no cut-off
general        hybrid in the video, top 12 (comparison: 20), plus the chunk before and after each transcript hit
summary        every transcript chunk and every visual description
library        hybrid over every video, top 20, at most 3 per video, grouped by video
=============  =============================================================================================

Reranking (I16) re-scores the top 40 candidates of the hybrid parts and cuts the top-k afterwards.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from wele.embedding.bge_m3 import Embedder, Embedding
from wele.qa.intent import COMPARISON_TOP_K, Intent
from wele.retrieval.rerank import Reranker, rerank_scores
from wele.vectordb.qdrant import ALIAS, SEARCH_PARAMS, QdrantClient

log = logging.getLogger("wele.retrieval")

LEG_LIMIT = 40
VISUAL_TYPES = ("visual_description", "ocr_text")
VISUAL_KIND_TOP_K = 4


@dataclass
class Hit:
    record_id: str
    payload: dict[str, Any]
    score: float = 0.0
    primary: bool = False  # PRIMARY evidence (point and visual plans): never reranked away
    origin: str = "hybrid"  # primary | hybrid | neighbour | range | summary | context

    @property
    def start(self) -> float:
        return float(self.payload.get("start_timestamp", 0.0))

    @property
    def end(self) -> float:
        return float(self.payload.get("end_timestamp", 0.0))

    @property
    def video_id(self) -> str:
        return str(self.payload.get("video_id", ""))


@dataclass
class QueryVectors:
    orig: Embedding
    en: Embedding

    @classmethod
    def embed(cls, embedder: Embedder, question: str, question_en: str | None) -> QueryVectors:
        if question_en and question_en.strip() and question_en != question:
            orig, en = embedder.embed([question, question_en])
            return cls(orig, en)
        (orig,) = embedder.embed([question])
        return cls(orig, orig)


@dataclass
class Plan:
    """What a plan retrieved. ``hits`` are in evidence order; ``groups`` keeps the library grouping."""

    name: str
    hits: list[Hit] = field(default_factory=list)
    reranked: bool = False
    groups: list[str] = field(default_factory=list)  # video IDs in rank order (library plan)


# Filters ---------------------------------------------------------------------------------------------------

def _match(key: str, value: Any) -> dict[str, Any]:
    return {"key": key, "match": {"value": value}}


def window_filter(video_id: str, lo: float, hi: float, content_types: Sequence[str] | None = None,
                  visual_kind: str | None = None) -> dict[str, Any]:
    """Records of the video whose span overlaps [lo, hi] (``start <= hi`` and ``end >= lo``)."""
    must: list[dict[str, Any]] = [_match("video_id", video_id),
                                  {"key": "start_timestamp", "range": {"lte": hi}},
                                  {"key": "end_timestamp", "range": {"gte": lo}}]
    if content_types:
        must.append({"key": "content_type", "match": {"any": list(content_types)}})
    if visual_kind:
        must.append(_match("visual_kind", visual_kind))
    return {"must": must}


def video_only(video_id: str, content_types: Sequence[str] | None = None, visual_kind: str | None = None) -> dict[str, Any]:
    must: list[dict[str, Any]] = [_match("video_id", video_id)]
    if content_types:
        must.append({"key": "content_type", "match": {"any": list(content_types)}})
    if visual_kind:
        must.append(_match("visual_kind", visual_kind))
    return {"must": must}


def hybrid_body(vectors: QueryVectors, flt: dict[str, Any] | None, limit: int) -> dict[str, Any]:
    legs = (("dense_orig", vectors.orig.dense), ("sparse_orig", vectors.orig.sparse()),
            ("dense_en", vectors.en.dense), ("sparse_en", vectors.en.sparse()))
    prefetch = []
    for using, query in legs:
        leg: dict[str, Any] = {"query": query, "using": using, "limit": LEG_LIMIT}
        if using.startswith("dense"):  # hnsw_ef and rescoring apply to the dense HNSW legs
            leg["params"] = SEARCH_PARAMS
        if flt:
            leg["filter"] = flt
        prefetch.append(leg)
    return {"prefetch": prefetch, "query": {"fusion": "rrf"}, "limit": limit, "with_payload": True}


# The searcher ----------------------------------------------------------------------------------------------

@dataclass
class Searcher:
    client: QdrantClient
    vectors: QueryVectors
    question: str
    question_en: str | None
    reranker: Reranker | None = None  # set when rerank_enabled is on
    rerank_candidates: int = LEG_LIMIT
    point_window_s: float = 15.0
    top_k_point: int = 8
    top_k_general: int = 12
    top_k_library: int = 20
    library_max_per_video: int = 3
    collection: str = ALIAS
    reranked: bool = field(default=False, init=False)

    # Primitives ---------------------------------------------------------------------------------------------
    def hybrid(self, flt: dict[str, Any] | None, top_k: int) -> list[Hit]:
        limit = max(top_k, self.rerank_candidates) if self.reranker is not None else top_k
        points = self.client.query(self.collection, hybrid_body(self.vectors, flt, limit))
        hits = [Hit(str(p["id"]), p.get("payload") or {}, float(p.get("score") or 0.0)) for p in points]
        if self.reranker is not None and hits:
            hits = self.rerank(hits)
        return hits[:top_k]

    def rerank(self, hits: list[Hit]) -> list[Hit]:
        assert self.reranker is not None
        orig = [str(h.payload.get("content_text") or "") for h in hits]
        en = [str(h.payload.get("content_text_en") or "") or None for h in hits]
        scores = rerank_scores(self.reranker, self.question, self.question_en, orig, en)
        for hit, score in zip(hits, scores):
            hit.score = float(score)
        self.reranked = True
        return sorted(hits, key=lambda h: -h.score)

    def scroll(self, flt: dict[str, Any], origin: str, *, primary: bool = False) -> list[Hit]:
        return [Hit(str(p["id"]), p.get("payload") or {}, 0.0, primary, origin) for p in self.client.scroll(self.collection, flt)]

    # Plans --------------------------------------------------------------------------------------------------
    def point(self, video_id: str, t: float) -> Plan:
        primary = self.scroll(window_filter(video_id, t, t), "primary", primary=True)
        w = self.point_window_s
        nearby = self.hybrid(window_filter(video_id, t - w, t + w), self.top_k_point)
        seen = {h.record_id for h in primary}
        rest = sorted((h for h in nearby if h.record_id not in seen), key=lambda h: (h.start, abs(h.start - t)))
        return Plan("point", [*_time_order(primary), *rest], self.reranked)

    def visual(self, video_id: str, t: float, visual_kind: str | None = None) -> Plan:
        w = self.point_window_s
        frames = self.scroll(window_filter(video_id, t, t, VISUAL_TYPES), "primary", primary=True)
        if not frames:  # the nearest frame within ± 15 s
            near = self.scroll(window_filter(video_id, t - w, t + w, VISUAL_TYPES), "primary", primary=True)
            if near:
                def distance(h: Hit) -> float:
                    return 0.0 if h.start <= t <= h.end else min(abs(h.start - t), abs(h.end - t))
                best = min(near, key=distance)
                frame_id = best.payload.get("frame_id")
                frames = [h for h in near if h.payload.get("frame_id") == frame_id]
        spoken = self.scroll(window_filter(video_id, t, t, ("audio_transcript",)), "context", primary=True)
        seen = {h.record_id for h in (*frames, *spoken)}
        extra = [h for h in self.hybrid(window_filter(video_id, t - w, t + w, VISUAL_TYPES, visual_kind), VISUAL_KIND_TOP_K)
                 if h.record_id not in seen]
        return Plan("visual", [*_time_order(frames), *_time_order(spoken), *_time_order(extra)], self.reranked)

    def range(self, video_id: str, t1: float, t2: float) -> Plan:
        hits = self.scroll(window_filter(video_id, t1, t2), "range")
        return Plan("range", _time_order(hits))

    def summary(self, video_id: str) -> Plan:
        hits = self.scroll(video_only(video_id, ("audio_transcript", "visual_description")), "summary")
        return Plan("summary", _time_order(hits))

    def general(self, video_id: str, *, comparison: bool = False, visual_kind: str | None = None) -> Plan:
        top_k = COMPARISON_TOP_K if comparison else self.top_k_general
        hits = self.hybrid(video_only(video_id), top_k)
        if visual_kind:  # "the diagram about ...": the matching frames as well
            seen = {h.record_id for h in hits}
            hits += [h for h in self.hybrid(video_only(video_id, VISUAL_TYPES, visual_kind), VISUAL_KIND_TOP_K)
                     if h.record_id not in seen]
        return Plan("general", self.with_neighbours(video_id, hits), self.reranked)

    def with_neighbours(self, video_id: str, hits: list[Hit]) -> list[Hit]:
        """Each transcript hit brings the chunk before and the chunk after it. Deduplicated, in time order."""
        wanted = sorted({int(h.payload["chunk_index"]) + d for h in hits if h.payload.get("content_type") == "audio_transcript"
                         and h.payload.get("chunk_index") is not None for d in (-1, 1)} - {-1})
        out = {h.record_id: h for h in hits}
        if wanted:
            flt = {"must": [_match("video_id", video_id), _match("content_type", "audio_transcript"),
                            {"key": "chunk_index", "match": {"any": wanted}}]}
            for h in self.scroll(flt, "neighbour"):
                out.setdefault(h.record_id, h)
        return _time_order(list(out.values()))

    def library(self, languages: Sequence[str] | None = None) -> Plan:
        flt = {"must": [{"key": "languages", "match": {"any": list(languages)}}]} if languages else None
        top_k, per_video = self.top_k_library, self.library_max_per_video
        if self.reranker is not None:
            hits = self.hybrid(flt, self.rerank_candidates)
        else:  # Qdrant query groups: at most 3 per video
            body = hybrid_body(self.vectors, flt, top_k)
            body.update({"group_by": "video_id", "group_size": per_video})
            result = self.client.request("POST", f"/collections/{self.collection}/points/query/groups", body) or {}
            hits = [Hit(str(p["id"]), p.get("payload") or {}, float(p.get("score") or 0.0))
                    for g in result.get("groups", []) for p in g.get("hits", [])]
        return group_by_video(hits, top_k, per_video, self.reranked)


def group_by_video(hits: Sequence[Hit], top_k: int, per_video: int, reranked: bool = False) -> Plan:
    """At most ``per_video`` hits per video and ``top_k`` in all, grouped by video in order of each video's best hit."""
    counts: dict[str, int] = {}
    kept: list[Hit] = []
    for hit in sorted(hits, key=lambda h: -h.score):
        if counts.get(hit.video_id, 0) >= per_video:
            continue
        counts[hit.video_id] = counts.get(hit.video_id, 0) + 1
        kept.append(hit)
        if len(kept) >= top_k:
            break
    order: list[str] = []
    for hit in kept:
        if hit.video_id not in order:
            order.append(hit.video_id)
    grouped = [h for vid in order for h in _time_order([k for k in kept if k.video_id == vid])]
    return Plan("library", grouped, reranked, order)


def _time_order(hits: Sequence[Hit]) -> list[Hit]:
    order = {"audio_transcript": 0, "visual_description": 1, "ocr_text": 2}
    return sorted(hits, key=lambda h: (h.start, order.get(str(h.payload.get("content_type")), 3), h.record_id))


def run_plan(searcher: Searcher, intent: Intent, video_id: str | None, *,
             on_progress: Callable[[str], None] | None = None) -> Plan:
    """The retrieval plan for ``intent`` (WF-04 section 4)."""
    if intent.kind == "library" or video_id is None:
        return searcher.library()
    if intent.kind == "point" and intent.t is not None:
        return searcher.point(video_id, intent.t)
    if intent.kind == "visual" and intent.t is not None:
        return searcher.visual(video_id, intent.t, intent.visual_kind)
    if intent.kind == "range" and intent.t1 is not None and intent.t2 is not None:
        return searcher.range(video_id, intent.t1, intent.t2)
    if intent.kind == "summary":
        return searcher.summary(video_id)
    return searcher.general(video_id, comparison=intent.comparison, visual_kind=intent.visual_kind)
