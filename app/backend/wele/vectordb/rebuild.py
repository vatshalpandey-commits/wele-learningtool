"""``wele index rebuild`` (WF-08 section 2, I5): build a new collection version from the ``records`` artifacts.

1. Snapshot the active collection (to ``local-storage/qdrant/snapshots/``, Qdrant's snapshot folder).
2. Create ``video_chunks__bge-m3__v<N+1>`` from the collection spec; ``index_versions`` row ``building``.
3. For every Ready video, embed its current ``records`` artifact (GPU lease per video) and upsert it.
4. Check: the point count equals the records, every point passes the AC-10 audit, 5 smoke queries return results.
5. Swap the alias in one call. The old version becomes ``retired``; retired versions older than 7 days are deleted.

While a version is ``building``, the worker does not start ingest, re-run or re-index jobs (WF-08: ingest pauses).
Videos whose records changed while the rebuild ran are embedded again before the swap. A failed rebuild marks its
version ``failed``, deletes the half-built collection and leaves the alias where it was.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from wele.embedding.bge_m3 import BATCH, Embedder, Embedding, batches_by_length
from wele.embedding.stages import assemble, plan_texts
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver
from wele.timeutil import from_iso, to_iso, utc_now, utc_now_iso
from wele.vectordb import qdrant as q
from wele.vectordb.audit import AuditReport, run_audit

log = logging.getLogger("wele.vectordb")

RETIRED_KEEP = timedelta(days=7)
BUILDING_FRESH = timedelta(hours=6)  # an older 'building' row is a crashed rebuild: it no longer pauses ingest
SMOKE_QUERIES = 5


class RebuildFailed(Exception):
    pass


def rebuild_in_progress(conn: Any) -> bool:
    """True while a fresh ``building`` version exists (the worker then holds back indexing jobs)."""
    row = conn.execute("SELECT created_at FROM index_versions WHERE status = 'building' ORDER BY created_at DESC LIMIT 1").fetchone()
    if row is None:
        return False
    try:
        return utc_now() - from_iso(row["created_at"]) < BUILDING_FRESH
    except ValueError:
        return False


@dataclass
class RebuildReport:
    old_collection: str | None
    new_collection: str
    snapshot: str | None = None
    videos: int = 0
    points: int = 0
    caught_up: int = 0
    smoke_hits: list[int] = field(default_factory=list)
    audit: AuditReport | None = None
    deleted_retired: list[str] = field(default_factory=list)


EmbedFn = Callable[[Sequence[str]], list[Embedding]]


class GpuEmbedder:
    """BGE-M3 under the GPU lease, loaded lazily, unloaded when someone else waits for the GPU and at the end."""

    def __init__(self, settings: Any, resolver: PathResolver, factory: Callable[[], Embedder]) -> None:
        from wele.worker.gpu_lease import GpuLease

        self.settings = settings
        self.lease = GpuLease(resolver.db_path, kind="worker", holder_id=f"wele-index-rebuild-{os.getpid()}")
        self.factory = factory
        self.engine: Embedder | None = None
        self.model_ref: str | None = None

    def embed_all(self, texts: Sequence[str]) -> list[Embedding | None]:
        results: list[Embedding | None] = [None] * len(texts)
        if not texts:
            return results
        with self.lease.hold("index rebuild", timeout_s=self.settings.gpu_lease_timeout_worker_s) as held:
            for group in batches_by_length(texts, BATCH):
                held.check()
                if self.engine is None:
                    self.engine = self.factory()
                    self.model_ref = self.engine.model_ref
                for i, embedding in zip(group, self.engine.embed([texts[i] for i in group])):
                    results[i] = embedding
            try:
                if int(self.lease.state().waiting) > 0:
                    self.close()
            except Exception:
                pass
        return results

    def close(self) -> None:
        engine, self.engine = self.engine, None
        if engine is not None:
            engine.close()


def _ready_videos(resolver: PathResolver) -> list[str]:
    with closing(connect(resolver.db_path)) as conn:
        return [r["video_id"] for r in conn.execute("SELECT video_id FROM videos WHERE status = 'ready' ORDER BY created_at, video_id")]


def _index_video(client: q.QdrantClient, collection: str, store: ArtifactStore, embedder: GpuEmbedder, embed_ref: str,
                 video_id: str) -> tuple[str | None, int]:
    """Embed and upsert the video's current records into ``collection``. Returns (records artifact id, count)."""
    info = store.current(video_id, "records")
    if info is None:
        return None, 0
    records = list(store.read(info)["data"]["records"])
    for record in records:  # the payload names the embedder that made the vectors in this collection
        record["embed_model"] = embed_ref
    plan = plan_texts(records)
    results = embedder.embed_all(plan.texts)
    vectors = assemble(records, plan, results, info.artifact_id, embed_ref, "full")
    by_id = {r["record_id"]: r for r in records}
    client.delete_filter(collection, q.video_filter(video_id))
    client.upsert(collection, [vectors.point(i, by_id[rid]) for i, rid in enumerate(vectors.ids)])
    return info.artifact_id, len(records)


def _smoke(client: q.QdrantClient, collection: str, store: ArtifactStore, embedder: GpuEmbedder, videos: Sequence[str]) -> list[int]:
    """Up to 5 queries made from record texts spread over the library; each must return at least one point."""
    texts: list[str] = []
    for video_id in videos:
        data = store.read_data(video_id, "records") or {"records": []}
        if data["records"]:
            texts.append(str(data["records"][len(data["records"]) // 2]["content_text"])[:300])
        if len(texts) >= SMOKE_QUERIES:
            break
    hits: list[int] = []
    embeddings = embedder.embed_all(texts)
    for embedding in embeddings:
        assert embedding is not None
        body = {"prefetch": [{"query": embedding.dense, "using": "dense_orig", "limit": 20},
                             {"query": embedding.sparse(), "using": "sparse_orig", "limit": 20}],
                "query": {"fusion": "rrf"}, "limit": 5, "with_payload": False, "params": q.SEARCH_PARAMS}
        hits.append(len(client.query(collection, body)))
    return hits


def purge_retired(client: q.QdrantClient, resolver: PathResolver, keep: timedelta = RETIRED_KEEP) -> list[str]:
    """Delete retired versions older than ``keep`` from Qdrant (the ``index_versions`` rows stay as history)."""
    deleted: list[str] = []
    cutoff = to_iso(utc_now() - keep)
    with closing(connect(resolver.db_path)) as conn:
        rows = conn.execute("SELECT collection_name FROM index_versions WHERE status = 'retired' AND retired_at < ?", (cutoff,)).fetchall()
    for row in rows:
        if client.collection_exists(row["collection_name"]):
            client.delete_collection(row["collection_name"])
            deleted.append(row["collection_name"])
    return deleted


def rebuild_index(settings: Any, resolver: PathResolver, client: q.QdrantClient, embedder: GpuEmbedder, embed_ref: str,
                  *, echo: Callable[[str], None] = lambda _: None) -> RebuildReport:
    store = ArtifactStore(resolver)
    with closing(connect(resolver.db_path)) as conn:
        if rebuild_in_progress(conn):
            raise RebuildFailed("Another index rebuild is running (an index version is 'building')")
        active = q.active_version(conn)
        version = q.next_version(conn)
        with transaction(conn):
            q.register_version(conn, version, embed_ref, "building")
    old = str(active["collection_name"]) if active is not None else None
    new = q.collection_name(version)
    report = RebuildReport(old, new)
    try:
        if old is not None and client.collection_exists(old):
            report.snapshot = client.snapshot(old)
            echo(f"Snapshot of {old}: {report.snapshot}")
        if client.collection_exists(new):  # left over from an older failed attempt
            client.delete_collection(new)
        client.create_collection(new)
        echo(f"Created {new}")
        done: dict[str, str | None] = {}
        expected = 0
        videos = _ready_videos(resolver)
        for n, video_id in enumerate(videos, 1):
            done[video_id], count = _index_video(client, new, store, embedder, embed_ref, video_id)
            expected += count
            echo(f"  [{n}/{len(videos)}] {video_id}: {count} records")
        # Catch up with videos that changed (or became ready) while the rebuild ran.
        for video_id in _ready_videos(resolver):
            current = store.current(video_id, "records")
            if done.get(video_id, "missing") != (current.artifact_id if current else None):
                old_count = 0
                if video_id in done and done[video_id] is not None:
                    old_count = client.count(new, q.video_filter(video_id))
                done[video_id], count = _index_video(client, new, store, embedder, embed_ref, video_id)
                expected += count - old_count
                report.caught_up += 1
        report.videos = len(done)
        report.points = client.count(new)
        if report.points != expected:
            raise RebuildFailed(f"{new} holds {report.points} points, but the records artifacts have {expected}")
        report.audit = run_audit(client.scroll(new, with_vector=True), resolver, new)
        if report.audit.bad_points or report.audit.orphans:
            raise RebuildFailed(f"The AC-10 audit failed on {new}: " + "; ".join(report.audit.lines()[1:4]))
        report.smoke_hits = _smoke(client, new, store, embedder, list(done))
        if any(h == 0 for h in report.smoke_hits):
            raise RebuildFailed(f"A smoke query returned nothing on {new}: {report.smoke_hits}")
        client.point_alias(new)  # the swap: one call
        now = utc_now_iso()
        with closing(connect(resolver.db_path)) as conn, transaction(conn):
            conn.execute("UPDATE index_versions SET status = 'retired', retired_at = ? WHERE status = 'active'", (now,))
            conn.execute("UPDATE index_versions SET status = 'active', activated_at = ?, point_count = ? WHERE index_version = ?",
                         (now, report.points, version))
        echo(f"Alias {q.ALIAS} -> {new}")
    except BaseException:
        with closing(connect(resolver.db_path)) as conn, transaction(conn):
            conn.execute("UPDATE index_versions SET status = 'failed' WHERE index_version = ?", (version,))
        try:
            if q.aliases_target(client) != new and client.collection_exists(new):
                client.delete_collection(new)
        except Exception:
            log.exception("Could not delete the half-built collection %s", new)
        raise
    finally:
        embedder.close()
    report.deleted_retired = purge_retired(client, resolver)
    return report
