"""The ``vector_upsert`` stage (WF-01 section 5), and the Qdrant part of deleting a video (WF-08 section 1).

Full run (an ingest, or any re-run without a scope):

1. delete the video's points for each ``content_type`` (filter delete);
2. upsert every record in batches of 128, each with ``wait``;
3. check that the point count of each content type equals the records;
4. set the video's counters, ``ready``, ``ready_at`` and ``pipeline_version``;
5. rewrite the manifest.

Scoped run (a transcript correction): upsert only the changed records, delete the points whose record no longer
exists, point the other points' ``artifact_id`` at the new ``records`` artifact, then steps 3-5.

This stage is the only one that sets a video ``ready``.
"""

from __future__ import annotations

import logging
from contextlib import closing
from typing import Any

import httpx

from wele import PIPELINE_VERSION
from wele.embedding.stages import Vectors, cache_path, current_records, embed_records, load_vectors
from wele.errors import WeleError
from wele.storage.db import connect, transaction
from wele.timeutil import utc_now_iso
from wele.vectordb import qdrant as q
from wele.worker.events import emit_event
from wele.worker.stages import StageContext, StageError

log = logging.getLogger("wele.vectordb")

CONTENT_TYPES = ("audio_transcript", "visual_description", "ocr_text")


def qdrant_for(ctx: StageContext) -> q.QdrantClient:
    """The worker's Qdrant client: ``worker.qdrant_factory()`` in tests, else a guarded client."""
    factory = getattr(ctx.worker, "qdrant_factory", None)
    if factory is not None:
        return factory()  # type: ignore[no-any-return]
    guard = getattr(ctx.worker, "guard", None)
    http = guard.http_client("qdrant", timeout=60.0) if guard is not None else httpx.Client(trust_env=False, timeout=60.0)
    return q.QdrantClient(http, ctx.settings.qdrant_url, timeout_s=60.0)


def _unavailable(error: Exception) -> StageError:
    return StageError("E_QDRANT_UNAVAILABLE", str(error)[:300], retryable=True)


def existing_payloads(ctx: StageContext, client: q.QdrantClient) -> dict[str, dict[str, Any]]:
    """``{record_id: payload}`` of the video's points in the collection (empty before the first index)."""
    try:
        if q.ALIAS not in client.aliases():
            return {}
        return {str(p["id"]): p.get("payload") or {} for p in client.scroll(q.ALIAS, q.video_filter(ctx.video_id or ""))}
    except q.QdrantUnavailable as error:
        raise _unavailable(error) from None


def _embed_ref(records: list[dict[str, Any]], vectors: Vectors | None) -> str:
    if vectors is not None:
        return vectors.embed_model
    return str(records[0]["embed_model"]) if records else ""


def vector_upsert_stage(ctx: StageContext) -> None:
    video_id = ctx.video_id or ""
    info, records = current_records(ctx)
    path = cache_path(ctx, info.artifact_id)
    vectors = load_vectors(path)
    if vectors is None or vectors.records_artifact != info.artifact_id:  # the file was swept: embed again
        vectors = embed_records(ctx, records, info.artifact_id, "full")
    by_id = {r["record_id"]: r for r in records}
    client = qdrant_for(ctx)
    try:
        collection = q.ensure_collection(client, ctx.resolver.db_path, _embed_ref(records, vectors))
        points = [vectors.point(i, by_id[rid]) for i, rid in enumerate(vectors.ids) if rid in by_id]
        ctx.check_job_lease()
        if vectors.mode == "scoped":
            existing = existing_payloads(ctx, client)
            client.upsert(q.ALIAS, points)
            client.delete_ids(q.ALIAS, [rid for rid in existing if rid not in by_id])
            client.set_payload(q.ALIAS, {"artifact_id": info.artifact_id}, q.video_filter(video_id))
        else:
            for content_type in CONTENT_TYPES:
                client.delete_filter(q.ALIAS, q.video_filter(video_id, content_type))
            for i in range(0, len(points), q.UPSERT_BATCH):
                ctx.check_job_lease()
                client.upsert(q.ALIAS, points[i:i + q.UPSERT_BATCH])
                ctx.progress(min(len(points), i + q.UPSERT_BATCH), max(1, len(points)))
        for content_type in CONTENT_TYPES:
            expected = sum(1 for r in records if r["content_type"] == content_type)
            stored = client.count(q.ALIAS, q.video_filter(video_id, content_type))
            if stored != expected:
                raise StageError("E_INTERNAL", f"Qdrant holds {stored} {content_type} points for this video, "
                                 f"but the records artifact has {expected}", retryable=True)
        q.update_point_count(client, ctx.resolver.db_path, collection)
    except q.QdrantUnavailable as error:
        raise _unavailable(error) from None
    except q.QdrantError as error:
        raise StageError("E_INTERNAL", str(error)[:300], retryable=False) from None
    finally:
        client.close()
    mark_ready(ctx, records)
    path.unlink(missing_ok=True)
    ctx.progress(1, 1)
    log.info("vector_upsert %s: %d records stored (%d upserted, %s)", video_id, len(records), len(points), vectors.mode)


def mark_ready(ctx: StageContext, records: list[dict[str, Any]]) -> None:
    video_id = ctx.video_id or ""
    segments = len({s for r in records if r["content_type"] == "audio_transcript" for s in r.get("segment_refs", [])})
    with closing(connect(ctx.resolver.db_path)) as conn:
        with transaction(conn):
            video = conn.execute("SELECT status, ready_at FROM videos WHERE video_id = ?", (video_id,)).fetchone()
            if video is None:
                raise StageError("E_INTERNAL", "The video of this job no longer exists", retryable=False)
            now = utc_now_iso()
            conn.execute(
                "UPDATE videos SET status = 'ready', progress = 1.0, ready_at = ?, pipeline_version = ?, record_count = ?,"
                " segment_count = ?, updated_at = ? WHERE video_id = ?",
                (video["ready_at"] if video["status"] == "ready" and video["ready_at"] else now, PIPELINE_VERSION,
                 len(records), segments, now, video_id))
            if video["status"] != "ready":
                emit_event(conn, "status_changed", "Video ready", job_id=ctx.job_id, video_id=video_id, stage=ctx.stage,
                           data={"scope": "video", "old": video["status"], "new": "ready", "progress": 1.0,
                                 "job_type": ctx.job["job_type"]})
        ctx.artifacts.write_manifest(video_id, conn)


# Deleting a video (WF-08 section 1, step 3.2) ---------------------------------------------------------------

def make_delete_hook(settings: Any, guard: Any = None, factory: Any = None, db_path: Any = None) -> Any:
    def delete_points(video_id: str) -> None:
        if db_path is not None:
            with closing(connect(db_path)) as conn:
                if conn.execute("SELECT 1 FROM index_versions LIMIT 1").fetchone() is None:
                    return  # no index was ever built: nothing to delete, and Qdrant need not be running
        if factory is not None:
            client = factory()
        else:
            http = guard.http_client("qdrant", timeout=60.0) if guard is not None else httpx.Client(trust_env=False, timeout=60.0)
            client = q.QdrantClient(http, settings.qdrant_url, timeout_s=60.0)
        try:
            if q.ALIAS not in client.aliases():
                return  # nothing was ever indexed
            client.delete_filter(q.ALIAS, q.video_filter(video_id))
        except q.QdrantUnavailable as error:
            raise WeleError("E_SERVICE_UNAVAILABLE", f"Qdrant is not reachable, so the video's search records cannot be "
                            f"deleted. Start Qdrant and delete again. ({error})", details={"service": "qdrant"}) from None
        finally:
            client.close()

    return delete_points


def register_delete_hook(settings: Any, guard: Any = None, factory: Any = None, db_path: Any = None) -> None:
    from wele.storage.deletion import register_delete_hook as register

    register("qdrant", make_delete_hook(settings, guard, factory, db_path))
