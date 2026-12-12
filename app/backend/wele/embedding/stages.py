"""The ``embedding`` stage (WF-01 section 5): BGE-M3 dense and sparse vectors for every record of ``records``.

* ``_orig`` vectors embed ``content_text``.
* ``_en`` vectors embed ``content_text_en``; visual and OCR records add a blank line and
  ``Spoken context: <spoken_context_en>`` (I13).
* An English record whose ``_en`` text equals its ``content_text`` copies its ``_orig`` vectors. A record whose pivot
  failed has no ``_en`` vectors.
* A scoped run (a transcript correction) embeds only the records that differ from the points already in Qdrant.

fp16, batches of 32 texts (longest first), at most 1,024 tokens, one GPU lease per batch. The vectors go to
``tmp/embeddings/<records artifact>.npz`` for ``vector_upsert``; Qdrant is the only lasting store of vectors.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from wele.asr.engines import GpuOutOfMemory, ModelMissing, ResolvedModel, gpu_device, is_oom, resolve_local
from wele.asr.stages import GpuSlot, run_gpu_batches
from wele.embedding.bge_m3 import BATCH, DIM, EMBED_KEY, BgeM3, Embedder, Embedding, batches_by_length
from wele.storage.artifacts import ArtifactInfo
from wele.worker.stages import StageContext, StageError

log = logging.getLogger("wele.embedding")

SPOKEN_PREFIX = "Spoken context: "


class EmbeddingBackends(Protocol):
    def resolve(self, model_key: str) -> ResolvedModel: ...
    def embedder(self, model: ResolvedModel, *, device: str) -> Embedder: ...


class DefaultEmbeddingBackends:
    def __init__(self, settings: Any) -> None:
        self.settings = settings

    def resolve(self, model_key: str) -> ResolvedModel:
        return resolve_local(model_key, self.settings)

    def embedder(self, model: ResolvedModel, *, device: str) -> Embedder:
        try:
            return BgeM3(model.path, model.ref, device=device)
        except Exception as error:
            if is_oom(error):
                raise GpuOutOfMemory(str(error)) from None
            raise ModelMissing(f"{model.model_id} could not be loaded: {type(error).__name__}: {error}"[:300]) from None


def backends_for(ctx: StageContext) -> EmbeddingBackends:
    return getattr(ctx.worker, "embedding_backends", None) or DefaultEmbeddingBackends(ctx.settings)


def en_text(record: dict[str, Any]) -> str | None:
    """What the ``_en`` vectors embed, or None when the record has none (its pivot failed)."""
    if record["pivot_status"] == "failed" or not str(record.get("content_text_en") or "").strip():
        return None
    text = str(record["content_text_en"])
    spoken = record.get("spoken_context_en")
    if record["content_type"] != "audio_transcript" and spoken:
        text = f"{text}\n\n{SPOKEN_PREFIX}{spoken}"
    return text


# The vector file between embedding and vector_upsert -----------------------------------------------------

@dataclass
class Vectors:
    """Vectors for some records of one ``records`` artifact. ``mode`` is ``full`` (every record) or ``scoped``."""

    records_artifact: str
    embed_model: str
    mode: str
    ids: list[str] = field(default_factory=list)
    orig: list[Embedding] = field(default_factory=list)
    en: list[Embedding | None] = field(default_factory=list)

    def point(self, i: int, payload: dict[str, Any]) -> dict[str, Any]:
        vector: dict[str, Any] = {"dense_orig": self.orig[i].dense, "sparse_orig": self.orig[i].sparse()}
        en = self.en[i]
        if en is not None:
            vector["dense_en"] = en.dense
            vector["sparse_en"] = en.sparse()
        return {"id": self.ids[i], "vector": vector, "payload": payload}


def cache_path(ctx: StageContext, records_artifact: str) -> Path:
    return ctx.resolver.tmp_dir / "embeddings" / f"{records_artifact}.npz"


def _pack(embeddings: Sequence[Embedding | None]) -> dict[str, np.ndarray]:
    present = np.array([e is not None for e in embeddings], dtype=bool)
    dense = np.array([e.dense if e is not None else [0.0] * DIM for e in embeddings], dtype=np.float32).reshape(-1, DIM)
    lengths = [len(e.sparse_indices) if e is not None else 0 for e in embeddings]
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    indices = np.array([i for e in embeddings if e is not None for i in e.sparse_indices], dtype=np.int64)
    values = np.array([v for e in embeddings if e is not None for v in e.sparse_values], dtype=np.float32)
    return {"present": present, "dense": dense, "offsets": offsets, "indices": indices, "values": values}


def _unpack(data: Any, prefix: str) -> list[Embedding | None]:
    present, dense, offsets = data[f"{prefix}present"], data[f"{prefix}dense"], data[f"{prefix}offsets"]
    indices, values = data[f"{prefix}indices"], data[f"{prefix}values"]
    out: list[Embedding | None] = []
    for i in range(len(present)):
        if not present[i]:
            out.append(None)
            continue
        a, b = int(offsets[i]), int(offsets[i + 1])
        out.append(Embedding([float(x) for x in dense[i]], [int(x) for x in indices[a:b]], [float(x) for x in values[a:b]]))
    return out


def save_vectors(path: Path, vectors: Vectors) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {"meta": np.array(json.dumps({"records_artifact": vectors.records_artifact,
                                                             "embed_model": vectors.embed_model, "mode": vectors.mode})),
                              "ids": np.array(vectors.ids, dtype=str)}
    for prefix, items in (("orig_", vectors.orig), ("en_", vectors.en)):
        for key, value in _pack(items).items():
            arrays[prefix + key] = value
    partial = path.with_suffix(".part.npz")
    np.savez(partial, **arrays)
    partial.replace(path)


def load_vectors(path: Path) -> Vectors | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            orig = _unpack(data, "orig_")
            return Vectors(meta["records_artifact"], meta["embed_model"], meta["mode"], [str(i) for i in data["ids"]],
                           [e for e in orig if e is not None], _unpack(data, "en_"))
    except Exception:
        log.exception("Could not read the vector file %s; embedding again", path)
        return None


# Embedding --------------------------------------------------------------------------------------------------

def _scope(ctx: StageContext) -> bool:
    params = json.loads(ctx.job.get("params") or "{}")
    return isinstance((params.get("scope") or {}).get("segment_ids"), list)


def changed_records(records: Sequence[dict[str, Any]], existing: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Records that are new or differ (ignoring ``artifact_id``) from the payloads already in Qdrant."""
    out = []
    for record in records:
        old = existing.get(record["record_id"])
        if old is None or {k: v for k, v in old.items() if k != "artifact_id"} != {k: v for k, v in record.items() if k != "artifact_id"}:
            out.append(record)
    return out


@dataclass
class TextPlan:
    """The distinct texts to embed for some records, and which text each record's ``_orig`` and ``_en`` vectors use
    (``None``: no ``_en`` vectors). English records point both at the same text, so they are embedded once."""

    texts: list[str]
    orig: list[int]
    en: list[int | None]


def plan_texts(records: Sequence[dict[str, Any]]) -> TextPlan:
    texts: list[str] = []
    index: dict[str, int] = {}

    def slot_of(text: str) -> int:
        if text not in index:
            index[text] = len(texts)
            texts.append(text)
        return index[text]

    orig = [slot_of(str(r["content_text"])) for r in records]
    en: list[int | None] = []
    for record, o in zip(records, orig):
        text = en_text(record)
        en.append(None if text is None else o if text == record["content_text"] else slot_of(text))
    return TextPlan(texts, orig, en)


def assemble(records: Sequence[dict[str, Any]], plan: TextPlan, results: Sequence[Embedding | None], records_artifact: str,
             embed_ref: str, mode: str) -> Vectors:
    orig = [results[s] for s in plan.orig]
    if any(e is None for e in orig):
        raise StageError("E_INTERNAL", "The embedder returned fewer vectors than texts", retryable=True)
    return Vectors(records_artifact, embed_ref, mode, [r["record_id"] for r in records], orig,  # type: ignore[arg-type]
                   [results[s] if s is not None else None for s in plan.en])


def embed_records(ctx: StageContext, records: Sequence[dict[str, Any]], records_artifact: str, mode: str) -> Vectors:
    backends = backends_for(ctx)
    try:
        model = backends.resolve(EMBED_KEY)
    except ModelMissing as error:
        raise StageError("E_MODEL_LOAD", str(error), retryable=False) from None
    plan = plan_texts(records)
    results: list[Embedding | None] = [None] * len(plan.texts)
    size = ctx.batch_size(BATCH)
    batches = [[group] for group in batches_by_length(plan.texts, size)]

    def work(engine: Embedder, group: list[int]) -> None:
        for i, embedding in zip(group, engine.embed([plan.texts[i] for i in group])):
            results[i] = embedding

    if plan.texts:
        slot = GpuSlot(lambda: backends.embedder(model, device=gpu_device()))
        run_gpu_batches(ctx, "embedding", slot, batches, work)
    return assemble(records, plan, results, records_artifact, model.ref, mode)


def current_records(ctx: StageContext) -> tuple[ArtifactInfo, list[dict[str, Any]]]:
    info = ctx.artifacts.current(ctx.video_id or "", "records")
    if info is None:
        raise StageError("E_INTERNAL", "There is no records artifact: chunking has not run", retryable=False)
    return info, list(ctx.artifacts.read(info)["data"]["records"])


def embedding_reuse(ctx: StageContext) -> bool | None:
    info = ctx.artifacts.current(ctx.video_id or "", "records")
    if info is None:
        return None
    found = load_vectors(cache_path(ctx, info.artifact_id))
    try:
        ref = backends_for(ctx).resolve(EMBED_KEY).ref
    except ModelMissing:
        return None
    return True if found is not None and found.embed_model == ref else None


def embedding_stage(ctx: StageContext) -> None:
    info, records = current_records(ctx)
    mode = "full"
    todo = records
    if _scope(ctx):
        from wele.vectordb.upsert import existing_payloads, qdrant_for

        client = qdrant_for(ctx)
        try:
            existing = existing_payloads(ctx, client)
        finally:
            client.close()
        if existing:
            mode = "scoped"
            todo = changed_records(records, existing)
    vectors = embed_records(ctx, todo, info.artifact_id, mode)
    save_vectors(cache_path(ctx, info.artifact_id), vectors)
    ctx.progress(1, 1)
    log.info("embedding %s: %d of %d records embedded (%s)", ctx.video_id, len(todo), len(records), mode)
