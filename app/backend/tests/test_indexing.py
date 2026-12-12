"""The Indexing stages end to end: pivot_translation, chunking, embedding and vector_upsert into a real
Qdrant, with IndicTrans2 and BGE-M3 faked. Also the AC-10 audit, a scoped re-index after a correction, the
rebuild into a new version with the alias swap, recovery from the manifests, video deletion, and the API views."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from indexing_fixtures import DURATION, EMBED_REF, FakeEmbedder, FakeEmbedding, FakeTranslation, seed_lecture
from qdrant_fixtures import QdrantServer, qdrant, qdrant_server  # noqa: F401  (fixtures)

from wele import jobs
from wele.asr.transcript import append_correction
from wele.config import Settings, load_settings
from wele.contracts.validate import validate
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect
from wele.storage.deletion import delete_video, unregister_delete_hook
from wele.storage.paths import PathResolver
from wele.vectordb import qdrant as q
from wele.vectordb.audit import run_audit
from wele.vectordb.rebuild import GpuEmbedder, rebuild_in_progress, rebuild_index
from wele.vectordb.register import register_indexing
from wele.vectordb.upsert import register_delete_hook
from wele.worker.runner import Worker
from wele.worker.stages import StageRegistry


@pytest.fixture
def settings(tmp_path: Path, qdrant: QdrantServer) -> Settings:  # noqa: F811
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=30,
                         worker_poll_interval_s=0.05, dev_allow_missing_stages=True, qdrant_url=qdrant.url)


@pytest.fixture
def worker(settings: Settings, storage: PathResolver, qdrant: QdrantServer) -> Worker:  # noqa: F811
    registry = StageRegistry()
    register_indexing(registry)
    made = Worker(settings, storage, registry=registry, worker_id="worker-test", sampler=None)
    made.translation_backends = FakeTranslation(made)  # type: ignore[attr-defined]
    made.embedding_backends = FakeEmbedding(made)  # type: ignore[attr-defined]
    made.qdrant_factory = qdrant.client  # type: ignore[attr-defined]
    return made


def q_rows(storage: PathResolver, sql: str, *args: Any) -> list[sqlite3.Row]:
    with closing(connect(storage.db_path)) as conn:
        return conn.execute(sql, args).fetchall()


def run(worker: Worker, job_id: str) -> str:
    job = worker.lease_next_job()
    assert job is not None and job["job_id"] == job_id
    return worker.run_job(job)


def index_video(worker: Worker, storage: PathResolver, make_video: Callable[..., str], **seed: Any) -> str:
    video_id = make_video(title="Gradient descent")
    seed_lecture(storage, video_id, **seed)
    with closing(connect(storage.db_path)) as conn:
        job_id = jobs.create_rerun(conn, video_id, "pivot_translation")
    assert run(worker, job_id) == "succeeded"
    return video_id


def points(server: QdrantServer, video_id: str | None = None, *, vectors: bool = True) -> list[dict[str, Any]]:
    client = server.client()
    try:
        return list(client.scroll(q.ALIAS, q.video_filter(video_id) if video_id else None, with_vector=vectors))
    finally:
        client.close()


def records(storage: PathResolver, video_id: str) -> list[dict[str, Any]]:
    return ArtifactStore(storage).read_data(video_id, "records")["records"]  # type: ignore[index]


# The pipeline ---------------------------------------------------------------------------------------------

def test_a_lecture_becomes_ready_with_schema_valid_records_and_four_vectors(
        worker: Worker, storage: PathResolver, make_video: Callable[..., str], qdrant: QdrantServer) -> None:  # noqa: F811
    video_id = index_video(worker, storage, make_video)
    (video,) = q_rows(storage, "SELECT * FROM videos WHERE video_id = ?", video_id)
    assert video["status"] == "ready" and video["ready_at"] and video["pipeline_version"] == "1.0.0"
    assert video["progress"] == 1.0

    pivot = ArtifactStore(storage).read_data(video_id, "pivot")["items"]  # type: ignore[index]
    by_id = {i["item_id"]: i for i in pivot}
    assert by_id["s_00000"] == {"item_kind": "segment", "item_id": "s_00000", "source_language": "en",
                                "text_en": "Welcome to the lecture.", "status": "source_en"}
    assert by_id["s_00005"]["status"] == "translated" and by_id["s_00005"]["text_en"].startswith("Meaning")
    assert by_id["s_00007"]["status"] == "translated" and "12:30" in by_id["s_00007"]["text_en"]  # a protected time
    assert by_id["s_00009"]["source_language"] == "mixed" and "gradient_descent" in by_id["s_00009"]["text_en"]
    assert by_id["kf_00001"]["status"] == "source_en"
    # OCR: the Hindi line is translated, the Latin line is kept as is; the empty frame is not an item.
    assert by_id["kf_00002"]["status"] == "translated"
    assert by_id["kf_00002"]["text_en"].split("\n")[1] == "learning_rate = 0.01" and "kf_00003" not in by_id
    translation: FakeTranslation = worker.translation_backends  # type: ignore[attr-defined]
    assert {c[:2] for c in translation.calls} == {("hi", "en")} and translation.loads == 1 and translation.closed == 1

    recs = records(storage, video_id)
    kinds = [r["content_type"] for r in recs]
    assert kinds.count("visual_description") == 3 and kinds.count("ocr_text") == 2  # kf_00003 has no text
    stored = points(qdrant, video_id)
    assert len(stored) == len(recs) == video["record_count"]
    for point in stored:
        assert set(point["vector"]) == {"dense_orig", "sparse_orig", "dense_en", "sparse_en"}
        assert point["id"] == point["payload"]["record_id"]
        validate("vector_record.schema.json", None, {"id": point["id"], "vector": point["vector"], "payload": point["payload"]})
    assert {p["payload"]["embed_model"] for p in stored} == {EMBED_REF}

    # English records copy their vectors; translated ones have their own.
    english = next(p for p in stored if p["payload"]["content_type"] == "audio_transcript" and p["payload"]["language"] == "en")
    assert english["vector"]["dense_en"] == english["vector"]["dense_orig"]
    hindi = next(p for p in stored if p["payload"]["pivot_status"] == "translated" and p["payload"]["content_type"] == "audio_transcript")
    assert hindi["vector"]["dense_en"] != hindi["vector"]["dense_orig"]

    # I13: slide records carry what was said, and embed it into the _en vectors only.
    slide = next(r for r in recs if r["content_type"] == "visual_description" and r["frame_id"] == "kf_00001")
    assert slide["spoken_context_en"].startswith("Welcome to the lecture. Today we discuss gradient descent.")
    embedded: FakeEmbedding = worker.embedding_backends  # type: ignore[attr-defined]
    assert f"{slide['content_text']}\n\nSpoken context: {slide['spoken_context_en']}" in embedded.texts
    slide_point = next(p for p in stored if p["id"] == slide["record_id"])
    assert slide_point["vector"]["dense_en"] != slide_point["vector"]["dense_orig"]
    assert ArtifactStore(storage).current(video_id, "manifest") is None  # the manifest is a file, not a row
    manifest = json.loads(storage.physical(f"local-storage/artifacts/{video_id}/manifest.json").read_text(encoding="utf-8"))
    assert {"pivot", "records"} <= set(manifest["data"]["current"])
    assert not list((storage.tmp_dir / "embeddings").glob("*.npz")), "the vector file is removed after the upsert"
    (version,) = q_rows(storage, "SELECT * FROM index_versions")
    assert (version["collection_name"], version["status"], version["point_count"]) == ("video_chunks__bge-m3__v1", "active", len(recs))


def test_the_collection_follows_the_spec(worker: Worker, storage: PathResolver, make_video: Callable[..., str],
                                         qdrant: QdrantServer) -> None:  # noqa: F811
    index_video(worker, storage, make_video)
    client = qdrant.client()
    try:
        assert client.aliases() == {"video_chunks": "video_chunks__bge-m3__v1"}
        info = client.collection_info("video_chunks__bge-m3__v1")
    finally:
        client.close()
    assert info is not None
    config = info["config"]
    vectors = config["params"]["vectors"]
    assert {k: (v["size"], v["distance"], v["on_disk"]) for k, v in vectors.items()} == {
        "dense_orig": (1024, "Cosine", True), "dense_en": (1024, "Cosine", True)}
    assert set(config["params"]["sparse_vectors"]) == {"sparse_orig", "sparse_en"}
    assert config["params"]["on_disk_payload"] is True
    assert (config["hnsw_config"]["m"], config["hnsw_config"]["ef_construct"]) == (16, 128)
    assert config["quantization_config"]["scalar"] == {"type": "int8", "quantile": 0.99, "always_ram": True}
    schema = info["payload_schema"]
    assert set(schema) == {"video_id", "content_type", "language", "languages", "start_timestamp", "end_timestamp",
                           "visual_kind", "embed_model", "pipeline_version"}
    assert schema["video_id"]["params"]["is_tenant"] is True and schema["start_timestamp"]["data_type"] == "float"


def test_record_ids_stay_the_same_across_reruns(worker: Worker, storage: PathResolver, make_video: Callable[..., str],
                                                qdrant: QdrantServer) -> None:  # noqa: F811
    video_id = index_video(worker, storage, make_video)
    first = records(storage, video_id)
    with closing(connect(storage.db_path)) as conn:
        job_id = jobs.create_rerun(conn, video_id, "chunking")
    assert run(worker, job_id) == "succeeded"
    second = records(storage, video_id)
    assert [r["record_id"] for r in second] == [r["record_id"] for r in first]
    assert [r["created_at"] for r in second] == [r["created_at"] for r in first], "unchanged records keep created_at"
    assert second[0]["artifact_id"] != first[0]["artifact_id"]
    stored = points(qdrant, video_id, vectors=False)
    assert sorted(p["id"] for p in stored) == sorted(r["record_id"] for r in second)
    assert {p["payload"]["artifact_id"] for p in stored} == {second[0]["artifact_id"]}


def test_the_audit_passes_on_the_fixture_collection_and_catches_bad_points(
        worker: Worker, storage: PathResolver, make_video: Callable[..., str], qdrant: QdrantServer) -> None:  # noqa: F811
    video_id = index_video(worker, storage, make_video)
    report = run_audit(points(qdrant), storage, "video_chunks__bge-m3__v1")
    assert report.passed, report.lines()
    assert report.points == len(records(storage, video_id)) and report.lines()[-1] == "PASSED"

    bad = points(qdrant, video_id)
    broken = dict(bad[0], payload={**bad[0]["payload"], "start_timestamp_hms": "00:00:09", "end_timestamp": DURATION + 5})
    del broken["vector"]["dense_orig"]
    report = run_audit([broken, *bad[1:]], storage, "video_chunks__bge-m3__v1")
    assert not report.passed and report.bad_points == 1
    text = " ".join(p for _, p in report.problems)
    assert "dense_orig" in text and "start_timestamp_hms" in text and "past the video's duration" in text
    report = run_audit(bad[1:], storage, "video_chunks__bge-m3__v1")  # a point missing from Qdrant
    assert not report.passed and not report.videos[0].counts_ok


def test_a_failed_pivot_keeps_only_the_original_vectors(worker: Worker, storage: PathResolver, make_video: Callable[..., str],
                                                        qdrant: QdrantServer) -> None:  # noqa: F811
    from indexing_fixtures import SEGMENTS

    segments = [*SEGMENTS[:5], (25.5, 29.5, "hi", "FAILME यह वाक्य", "indicconformer"), *SEGMENTS[6:]]
    video_id = index_video(worker, storage, make_video, segments=segments)
    pivot = {i["item_id"]: i for i in ArtifactStore(storage).read_data(video_id, "pivot")["items"]}  # type: ignore[index]
    assert pivot["s_00005"] == {"item_kind": "segment", "item_id": "s_00005", "source_language": "hi", "text_en": "",
                                "status": "failed"}
    record = next(r for r in records(storage, video_id) if "s_00005" in r.get("segment_refs", []))
    assert record["pivot_status"] == "failed" and record["content_text_en"] == "" and record["pivot_model"] is None
    point = next(p for p in points(qdrant, video_id) if p["id"] == record["record_id"])
    assert set(point["vector"]) == {"dense_orig", "sparse_orig"}
    assert run_audit(points(qdrant), storage, "video_chunks__bge-m3__v1").passed
    warnings = q_rows(storage, "SELECT data FROM job_events WHERE level = 'warning' AND stage = 'pivot_translation'")
    assert [json.loads(w["data"])["code"] for w in warnings] == ["W_PIVOT_FAILED"]


# Re-runs (I5, WF-01 section 7) -------------------------------------------------------------------------------

def test_a_correction_re_indexes_only_what_changed_in_seconds(worker: Worker, storage: PathResolver,
                                                              make_video: Callable[..., str], qdrant: QdrantServer) -> None:  # noqa: F811
    video_id = index_video(worker, storage, make_video)
    before = {p["id"]: p for p in points(qdrant, video_id)}
    translation: FakeTranslation = worker.translation_backends  # type: ignore[attr-defined]
    embedding: FakeEmbedding = worker.embedding_backends  # type: ignore[attr-defined]
    translation.sentences.clear()
    embedding.texts.clear()

    append_correction(ArtifactStore(storage), video_id, "s_00006", "यह बहुत ही आसान है")
    with closing(connect(storage.db_path)) as conn:
        job_id = jobs.create_rerun(conn, video_id, "pivot_translation",
                                   {"scope": {"segment_ids": ["s_00006"]}, "reason": "transcript_correction"})
    started = time.monotonic()
    assert run(worker, job_id) == "succeeded"
    elapsed = time.monotonic() - started
    assert elapsed < 10, f"the partial re-index took {elapsed:.1f} s"

    assert len(translation.sentences) == 1, "only the corrected segment is translated again"
    recs = records(storage, video_id)
    changed = next(r for r in recs if "s_00006" in r.get("segment_refs", []))
    assert "यह बहुत ही आसान है" in changed["content_text"]
    after = {p["id"]: p for p in points(qdrant, video_id)}
    assert set(after) == set(before) == {r["record_id"] for r in recs}
    assert after[changed["record_id"]]["payload"]["content_text"] == changed["content_text"]
    assert after[changed["record_id"]]["vector"]["dense_orig"] != before[changed["record_id"]]["vector"]["dense_orig"]
    # The kf_00002 records include the corrected segment in their spoken context; the rest is untouched.
    assert changed["content_text"] in embedding.texts
    untouched = [rid for rid in after if rid != changed["record_id"] and after[rid]["payload"]["content_type"] == "audio_transcript"]
    assert untouched and all(after[rid]["vector"] == before[rid]["vector"] for rid in untouched)
    assert {p["payload"]["artifact_id"] for p in after.values()} == {recs[0]["artifact_id"]}
    assert q_rows(storage, "SELECT status FROM videos WHERE video_id = ?", video_id)[0]["status"] == "ready"
    assert run_audit(points(qdrant), storage, "video_chunks__bge-m3__v1").passed


def test_a_removed_chunk_boundary_deletes_the_old_point(worker: Worker, storage: PathResolver, make_video: Callable[..., str],
                                                        qdrant: QdrantServer, settings: Settings) -> None:  # noqa: F811
    video_id = index_video(worker, storage, make_video)
    first = {r["record_id"] for r in records(storage, video_id)}
    worker.settings = settings.model_copy(update={"chunk_target_s": 50.0})  # a new chunking policy: boundaries move
    with closing(connect(storage.db_path)) as conn:
        job_id = jobs.create_rerun(conn, video_id, "chunking")
    assert run(worker, job_id) == "succeeded"
    second = {r["record_id"] for r in records(storage, video_id)}
    assert second != first
    assert {p["id"] for p in points(qdrant, video_id, vectors=False)} == second, "no orphaned records"


def test_a_reindex_job_rebuilds_the_vectors_from_the_records(worker: Worker, storage: PathResolver,
                                                             make_video: Callable[..., str], qdrant: QdrantServer) -> None:  # noqa: F811
    video_id = index_video(worker, storage, make_video)
    client = qdrant.client()
    try:
        client.delete_filter(q.ALIAS, q.video_filter(video_id, "ocr_text"))  # a damaged index
    finally:
        client.close()
    with closing(connect(storage.db_path)) as conn:
        conn.execute("INSERT INTO jobs (job_id, job_type, video_id, status, params, created_at) VALUES"
                     " ('11111111-1111-4111-8111-111111111111', 'reindex', ?, 'queued', '{}', '2026-11-07T00:00:00Z')", (video_id,))
    assert run(worker, "11111111-1111-4111-8111-111111111111") == "succeeded"
    assert len(points(qdrant, video_id, vectors=False)) == len(records(storage, video_id))


def test_stale_artifacts_are_detected_from_model_and_params(worker: Worker, storage: PathResolver,
                                                            make_video: Callable[..., str], qdrant: QdrantServer) -> None:  # noqa: F811
    from wele.multilingual.pivot import pivot_reuse
    from wele.worker.stages import StageContext

    video_id = index_video(worker, storage, make_video)
    job = {"job_id": "x", "video_id": video_id, "params": "{}", "job_type": "ingest"}
    ctx = StageContext(worker.settings, storage, job, "pivot_translation", 1, worker)
    assert pivot_reuse(ctx) == ArtifactStore(storage).current(video_id, "pivot").artifact_id  # type: ignore[union-attr]

    class NewModel(FakeTranslation):
        def resolve(self, model_key: str):  # type: ignore[no-untyped-def]
            found = super().resolve(model_key)
            return type(found)(found.model_key, found.model_id, found.path, "ffffffffffff0000")

    worker.translation_backends = NewModel(worker)  # type: ignore[attr-defined]
    assert pivot_reuse(ctx) is None, "a different model_ref makes the pivot stale"


# Rebuild and recovery (WF-08 sections 2-3) -------------------------------------------------------------------

def test_a_rebuild_fills_a_new_version_and_swaps_the_alias(worker: Worker, storage: PathResolver, settings: Settings,
                                                           make_video: Callable[..., str], qdrant: QdrantServer) -> None:  # noqa: F811
    first = index_video(worker, storage, make_video)
    second = index_video(worker, storage, make_video)
    expected = len(records(storage, first)) + len(records(storage, second))
    loads: list[int] = []
    embedder = GpuEmbedder(settings, storage, lambda: loads.append(1) or FakeEmbedder(None))
    client = qdrant.client()
    try:
        report = rebuild_index(settings, storage, client, embedder, EMBED_REF)
        assert client.aliases() == {"video_chunks": "video_chunks__bge-m3__v2"}
        assert client.count("video_chunks__bge-m3__v2") == expected
        assert client.collection_exists("video_chunks__bge-m3__v1"), "the old version is retired, not deleted yet"
    finally:
        client.close()
    assert (report.old_collection, report.new_collection, report.points, report.videos) == (
        "video_chunks__bge-m3__v1", "video_chunks__bge-m3__v2", expected, 2)
    assert report.audit is not None and report.audit.passed and len(report.smoke_hits) == 2 and all(report.smoke_hits)
    assert report.snapshot and (qdrant.snapshots / "video_chunks__bge-m3__v1" / report.snapshot).is_file()
    rows = {r["index_version"]: r for r in q_rows(storage, "SELECT * FROM index_versions")}
    assert (rows[1]["status"], rows[2]["status"], rows[2]["point_count"]) == ("retired", "active", expected)
    assert rows[1]["retired_at"] and loads == [1]
    assert run_audit(points(qdrant), storage, "video_chunks__bge-m3__v2").passed

    # Retired versions are deleted after 7 days.
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE index_versions SET retired_at = '2026-01-01T00:00:00Z' WHERE index_version = 1")
    from wele.vectordb.rebuild import purge_retired

    client = qdrant.client()
    try:
        assert purge_retired(client, storage) == ["video_chunks__bge-m3__v1"]
        assert not client.collection_exists("video_chunks__bge-m3__v1")
    finally:
        client.close()


def test_a_failed_rebuild_leaves_the_alias_alone(worker: Worker, storage: PathResolver, settings: Settings,
                                                 make_video: Callable[..., str], qdrant: QdrantServer) -> None:  # noqa: F811
    video_id = index_video(worker, storage, make_video)

    class Broken(FakeEmbedder):
        def embed(self, texts):  # type: ignore[no-untyped-def]
            out = super().embed(texts)
            return [type(e)(e.dense[:10], e.sparse_indices, e.sparse_values) for e in out]  # wrong size: Qdrant refuses

    client = qdrant.client()
    try:
        with pytest.raises(q.QdrantError):
            rebuild_index(settings, storage, client, GpuEmbedder(settings, storage, lambda: Broken(None)), EMBED_REF)
        assert client.aliases() == {"video_chunks": "video_chunks__bge-m3__v1"}
        assert not client.collection_exists("video_chunks__bge-m3__v2")
    finally:
        client.close()
    assert [r["status"] for r in q_rows(storage, "SELECT status FROM index_versions ORDER BY index_version")] == ["active", "failed"]
    assert len(points(qdrant, video_id, vectors=False)) == len(records(storage, video_id))


def test_indexing_jobs_wait_while_a_rebuild_is_building(worker: Worker, storage: PathResolver, make_video: Callable[..., str],
                                                        make_job: Callable[..., str]) -> None:
    video_id = make_video()
    with closing(connect(storage.db_path)) as conn:
        q.register_version(conn, 7, EMBED_REF, "building")
        assert rebuild_in_progress(conn)
    ingest = make_job("ingest", video_id)
    backup = make_job("backup", None)
    job = worker.lease_next_job()
    assert job is not None and job["job_id"] == backup, "only jobs that do not write the index run"
    assert worker.lease_next_job() is None
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE index_versions SET status = 'failed'")
    assert worker.lease_next_job()["job_id"] == ingest  # type: ignore[index]


def test_sqlite_is_recovered_from_the_manifests(worker: Worker, storage: PathResolver, settings: Settings,
                                                make_video: Callable[..., str], qdrant: QdrantServer) -> None:  # noqa: F811
    from wele.storage.recover import recover_library

    ready = index_video(worker, storage, make_video)
    partial = make_video(title="Not indexed yet")
    seed_lecture(storage, partial)  # artifacts up to visual_description, nothing in Qdrant
    before = {r["artifact_id"]: r["is_current"] for r in q_rows(storage, "SELECT * FROM stage_artifacts")}
    counts = q_rows(storage, "SELECT segment_count, frame_count, record_count, duration_s FROM videos WHERE video_id = ?", ready)[0]
    client = qdrant.client()
    try:
        report = recover_library(settings, storage, qdrant_counts=lambda vid: client.count(q.ALIAS, q.video_filter(vid)))
    finally:
        client.close()
    assert report.backup is not None and report.backup.is_file() and not report.skipped
    assert dict(report.videos) == {ready: "ready", partial: "queued"}
    videos = {r["video_id"]: r for r in q_rows(storage, "SELECT * FROM videos")}
    assert videos[ready]["status"] == "ready" and videos[ready]["title"] == "Gradient descent"
    assert (videos[ready]["segment_count"], videos[ready]["frame_count"], videos[ready]["record_count"], videos[ready]["duration_s"]) == tuple(counts)
    assert videos[partial]["status"] == "queued"
    assert [r["job_type"] for r in q_rows(storage, "SELECT job_type FROM jobs WHERE video_id = ?", partial)] == ["ingest"]
    after = {r["artifact_id"]: r["is_current"] for r in q_rows(storage, "SELECT * FROM stage_artifacts")}
    assert after == before
    revision = q_rows(storage, "SELECT revision FROM models WHERE model_key = 'mt.indictrans2-indic-en'")[0]["revision"]
    assert revision == "ac3daf0ecd37"


# Deleting a video and the API views --------------------------------------------------------------------------

def test_deleting_a_video_removes_its_points(worker: Worker, storage: PathResolver, settings: Settings,
                                             make_video: Callable[..., str], qdrant: QdrantServer) -> None:  # noqa: F811
    gone = index_video(worker, storage, make_video)
    kept = index_video(worker, storage, make_video)
    register_delete_hook(settings, factory=qdrant.client, db_path=storage.db_path)
    try:
        delete_video(storage, gone)
    finally:
        unregister_delete_hook("qdrant")
    assert points(qdrant, gone, vectors=False) == []
    assert len(points(qdrant, kept, vectors=False)) == len(records(storage, kept))


def test_deleting_without_an_index_does_not_need_qdrant(storage: PathResolver, make_video: Callable[..., str]) -> None:
    video_id = make_video()
    dead = load_settings(env_file=None, data_root=storage.data_root, qdrant_url="http://127.0.0.1:1")
    register_delete_hook(dead, db_path=storage.db_path)
    try:
        delete_video(storage, video_id)
    finally:
        unregister_delete_hook("qdrant")
    assert q_rows(storage, "SELECT 1 FROM videos WHERE video_id = ?", video_id) == []


def test_the_english_transcript_and_the_spoken_context_are_served(worker: Worker, storage: PathResolver, settings: Settings,
                                                                  make_video: Callable[..., str]) -> None:
    from wele.api.app import create_app
    from wele.offline_guard import OfflineGuard

    video_id = index_video(worker, storage, make_video)
    app = create_app(settings, guard=OfflineGuard(enabled=True, db_path=storage.db_path))
    unregister_delete_hook("qdrant")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        body = client.get(f"/api/v1/videos/{video_id}/transcript", params={"view": "en"}).json()
        assert body["view"] == "en" and body["status"] == "ready"
        validate("api.schema.json", "Transcript", body)
        segs = {s["segment_id"]: s for s in body["segments"]}
        assert segs["s_00000"]["text"] == "Welcome to the lecture." and segs["s_00000"]["source_text"] is None
        assert segs["s_00005"]["language"] == "en" and segs["s_00005"]["source_text"] == "अब हम एक उदाहरण देखते हैं"
        assert segs["s_00005"]["text"].startswith("Meaning")
        detail = client.get(f"/api/v1/videos/{video_id}/frames/kf_00001").json()
        validate("api.schema.json", "FrameDetail", detail)
        assert detail["spoken_context_en"].startswith("Welcome to the lecture.")
        assert client.get(f"/api/v1/videos/{video_id}/frames/kf_00003").json()["spoken_context_en"].startswith("Now the summary.")
