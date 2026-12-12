"""bundles (I11), storage accounting, reclaim actions and archiving (I12), over real files and a real Qdrant.

Models are faked (IndicTrans2, BGE-M3), as in test_indexing; everything else runs for real: the ZIP, the hashes, the worker's
jobs, Qdrant, the API and FFmpeg for the playback copies."""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from indexing_fixtures import FakeEmbedding, FakeTranslation, fake_embedding, seed_lecture
from qdrant_fixtures import QdrantServer, qdrant, qdrant_exe, qdrant_server  # noqa: F401  (fixtures)

from wele import jobs
from wele.api.app import create_app
from wele.config import Settings, load_settings
from wele.contracts.validate import validate
from wele.offline_guard import OfflineGuard
from wele.storage import app_settings, bundles, reclaim, usage
from wele.storage.artifacts import ArtifactStore
from wele.storage.bootstrap import prepare_storage
from wele.storage.db import connect
from wele.storage.maintenance import Maintenance, register_maintenance
from wele.storage.originals import original_file
from wele.storage.paths import ArchiveUnavailableError, PathResolver
from wele.system import find_executable
from wele.vectordb.register import register_indexing
from wele.worker.builtin import register_builtin
from wele.worker.runner import Worker
from wele.worker.stages import StageRegistry

API_BASE = "http://127.0.0.1:8000"
GB = 1_000_000_000


def make_settings(root: Path, qdrant_url: str = "http://127.0.0.1:1") -> Settings:
    return load_settings(env_file=None, data_root=root / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=30,
                         worker_poll_interval_s=0.05, dev_allow_missing_stages=True, qdrant_url=qdrant_url,
                         ollama_url="http://127.0.0.1:1")


def make_worker(settings: Settings, storage: PathResolver, server: QdrantServer | None = None, *, builtin: bool = False) -> Worker:
    registry = StageRegistry()
    register_indexing(registry)
    register_maintenance(registry)
    if builtin:
        register_builtin(registry)
    worker = Worker(settings, storage, registry=registry, worker_id="worker-maintenance", sampler=None)
    worker.translation_backends = FakeTranslation(worker)  # type: ignore[attr-defined]
    worker.embedding_backends = FakeEmbedding(worker)  # type: ignore[attr-defined]
    if server is not None:
        worker.qdrant_factory = server.client  # type: ignore[attr-defined]
    return worker


def run_next(worker: Worker, job_id: str | None = None) -> str:
    job = worker.lease_next_job()
    assert job is not None, "no job was queued"
    if job_id:
        assert job["job_id"] == job_id
    return worker.run_job(job)


def sql(storage: PathResolver, query: str, *params: Any) -> list[Any]:
    with closing(connect(storage.db_path)) as conn:
        return conn.execute(query, params).fetchall()


def insert_video(storage: PathResolver, video_id: str, title: str = "Lecture") -> None:
    import hashlib

    with closing(connect(storage.db_path)) as conn:
        conn.execute(
            "INSERT INTO videos (video_id, sha256, source_type, original_filename, title, size_bytes, original_path) VALUES (?, ?, 'upload', ?, ?, 1234, ?)",
            (video_id, hashlib.sha256(f"video {video_id}".encode()).hexdigest(), f"{title}.mp4", title, f"local-storage/videos/{video_id}/source.mp4"))
        conn.commit()


def ready_lecture(storage: PathResolver, video_id: str, title: str = "Gradient descent") -> None:
    """A lecture with every upstream artifact; marked Ready without indexing (bundle checks need no vectors)."""
    insert_video(storage, video_id, title)
    seed_lecture(storage, video_id)
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE videos SET status = 'ready', progress = 1, language_shares = ?, primary_language = 'en' WHERE video_id = ?",
                     (json.dumps({"en": 0.5, "hi": 0.5}), video_id))
        conn.commit()


def export(storage: PathResolver, video_ids: list[str], originals: bool = False) -> Path:
    bundle_id = bundles.new_bundle_id()
    return bundles.export_bundle(storage, bundle_id, video_ids, originals)


# Bundle format --------------------------------------------------------------------------------------------------

def test_a_bundle_follows_the_documented_layout(storage: PathResolver) -> None:
    vid = "11111111-1111-4111-8111-111111111111"
    insert_video(storage, vid)
    seed_lecture(storage, vid)
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE videos SET status = 'ready', poster_path = ?, language_shares = ? WHERE video_id = ?",
                     (f"local-storage/videos/{vid}/poster.webp", json.dumps({"en": 0.5, "hi": 0.5}), vid))
        conn.commit()
    storage.physical(f"local-storage/videos/{vid}/poster.webp").write_bytes(b"poster")
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE videos SET playback_strategy = 'remux', playback_path = ? WHERE video_id = ?", (f"local-storage/videos/{vid}/playback.mp4", vid))
        conn.commit()
    path = export(storage, [vid], originals=False)
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("bundle.json"))
        validate("bundle.schema.json", None, manifest)
        assert names[-1] == "bundle.json" and manifest["format"] == "welepack" and manifest["include_originals"] is False
        assert f"videos/{vid}/manifest.json" in names and f"videos/{vid}/media/poster.webp" in names
        assert f"videos/{vid}/media/playback.mp4" in names and not any("source." in n for n in names)  # originals left out
        assert any(n.startswith(f"videos/{vid}/frames/kf_") for n in names) and any("/frames/thumbs/kf_" in n for n in names)
        for forbidden in (".wav", ".db", ".sqlite", ".log"):
            assert not any(n.endswith(forbidden) for n in names)
        assert not any("local-storage" in n or ":" in n or ".." in n for n in names)  # no absolute paths
        kinds = {i.filename: i.compress_type for i in zf.infolist()}
        assert kinds[f"videos/{vid}/media/playback.mp4"] == zipfile.ZIP_STORED and kinds["bundle.json"] == zipfile.ZIP_DEFLATED
        assert all(zf.getinfo(f["path"]).file_size == f["size_bytes"] for v in manifest["videos"] for f in v["files"])
        assert manifest["videos"][0]["languages"] == ["en", "hi"]
    assert export(storage, [vid], originals=True) != path
    with zipfile.ZipFile(export(storage, [vid], originals=True)) as zf:
        assert f"videos/{vid}/media/source.mp4" in zf.namelist()


def test_export_refuses_a_video_that_is_not_ready(storage: PathResolver) -> None:
    from wele.errors import WeleError

    vid = "22222222-2222-4222-8222-222222222222"
    insert_video(storage, vid)
    with pytest.raises(WeleError) as error:
        export(storage, [vid])
    assert error.value.code == "E_CONFLICT"
    with pytest.raises(WeleError) as missing:
        export(storage, ["33333333-3333-4333-8333-333333333333"])
    assert missing.value.code == "E_NOT_FOUND"
    assert not list(storage.physical("local-storage/bundles").glob("*"))  # no partial file is left behind


# Rejected imports -----------------------------------------------------------------------------------------------

def rewrite(source: Path, target: Path, change: Callable[[dict[str, bytes], dict[str, Any]], list[tuple[str, bytes]] | None]) -> Path:
    """Copy a bundle, letting ``change`` edit its entries (name -> bytes) and ``bundle.json``; it may return extra entries."""
    with zipfile.ZipFile(source) as zf:
        entries = {i.filename: zf.read(i.filename) for i in zf.infolist()}
    manifest = json.loads(entries.pop("bundle.json"))
    extra = change(entries, manifest) or []
    with zipfile.ZipFile(target, "w") as out:
        for name, data in [*entries.items(), *extra]:
            out.writestr(zipfile.ZipInfo(name), data)
        out.writestr("bundle.json", json.dumps(manifest))
    return target


@pytest.fixture
def good_bundle(storage: PathResolver) -> tuple[Path, str]:
    vid = "44444444-4444-4444-8444-444444444444"
    ready_lecture(storage, vid)
    return export(storage, [vid]), vid


def import_into_fresh_root(tmp_path: Path, bundle: Path, name: str = "other") -> tuple[PathResolver, bundles.ImportReport | bundles.BundleInvalid]:
    other = prepare_storage(make_settings(tmp_path / name)).resolver
    try:
        return other, bundles.import_bundle(other, bundle)
    except bundles.BundleInvalid as error:
        return other, error


def assert_nothing_imported(resolver: PathResolver) -> None:
    assert not sql(resolver, "SELECT 1 FROM videos")
    assert not any(any(resolver.physical(f"local-storage/{d}").iterdir()) for d in ("videos", "artifacts", "frames"))


def test_a_valid_bundle_imports(tmp_path: Path, good_bundle: tuple[Path, str]) -> None:
    bundle, vid = good_bundle
    other, report = import_into_fresh_root(tmp_path, bundle)
    assert isinstance(report, bundles.ImportReport) and report.imported == [vid] and report.skipped == []
    (video,) = sql(other, "SELECT * FROM videos")
    assert video["status"] == "indexing" and video["title"] == "Gradient descent" and video["record_count"] == 0
    assert other.physical(video["original_path"]).parent.is_dir()
    assert sql(other, "SELECT COUNT(*) AS n FROM stage_artifacts WHERE video_id = ? AND is_current = 1", vid)[0]["n"] >= 4
    (job,) = sql(other, "SELECT * FROM jobs WHERE video_id = ?", vid)
    assert job["job_type"] == "rerun_stage" and job["from_stage"] == "embedding"  # vectors come from the local embedder
    again = bundles.import_bundle(other, bundle)
    assert again.imported == [] and again.skipped == [vid]  # a video already in the library is skipped


def test_zip_slip_is_rejected_before_anything_is_written(tmp_path: Path, good_bundle: tuple[Path, str]) -> None:
    bundle, vid = good_bundle
    for evil in (f"videos/{vid}/../../escape.txt", "../escape.txt", "/etc/passwd", f"videos/{vid}/C:/x"):
        tampered = rewrite(bundle, tmp_path / "evil.welepack", lambda entries, manifest, evil=evil: [(evil, b"pwned")])
        other, error = import_into_fresh_root(tmp_path, tampered)
        assert isinstance(error, bundles.BundleInvalid) and error.check == "paths", evil
        assert_nothing_imported(other)
        assert not (tmp_path / "escape.txt").exists()
        shutil.rmtree(tmp_path / "other")


def test_a_hash_mismatch_is_rejected(tmp_path: Path, good_bundle: tuple[Path, str]) -> None:
    bundle, vid = good_bundle

    def flip(entries: dict[str, bytes], manifest: dict[str, Any]) -> None:
        name = next(n for n in entries if "/frames/kf_" in n)
        entries[name] = entries[name][:-1] + bytes([entries[name][-1] ^ 1])  # same size, different bytes

    other, error = import_into_fresh_root(tmp_path, rewrite(bundle, tmp_path / "bad.welepack", flip))
    assert isinstance(error, bundles.BundleInvalid) and error.check == "entries" and "SHA-256" in error.detail
    assert_nothing_imported(other)


def test_wrong_sizes_unlisted_and_missing_entries_are_rejected(tmp_path: Path, good_bundle: tuple[Path, str]) -> None:
    bundle, vid = good_bundle

    def longer(entries: dict[str, bytes], manifest: dict[str, Any]) -> None:
        name = next(n for n in entries if "/frames/kf_" in n)
        entries[name] += b"extra"

    def unlisted(entries: dict[str, bytes], manifest: dict[str, Any]) -> list[tuple[str, bytes]]:
        return [(f"videos/{vid}/media/surprise.bin", b"?")]

    def missing(entries: dict[str, bytes], manifest: dict[str, Any]) -> None:
        del entries[next(n for n in entries if "/frames/kf_" in n)]

    for change, expect in ((longer, "not the"), (unlisted, "not listed"), (missing, "missing")):
        other, error = import_into_fresh_root(tmp_path, rewrite(bundle, tmp_path / "bad.welepack", change))
        assert isinstance(error, bundles.BundleInvalid) and error.check == "entries" and expect in error.detail, (change.__name__, error)
        assert_nothing_imported(other)
        shutil.rmtree(tmp_path / "other")


def test_an_oversized_bundle_is_rejected(tmp_path: Path, good_bundle: tuple[Path, str], monkeypatch: pytest.MonkeyPatch) -> None:
    bundle, vid = good_bundle
    monkeypatch.setattr(bundles, "MAX_ENTRIES", 5)  # the real limit is 100,000 entries
    other, error = import_into_fresh_root(tmp_path, bundle)
    assert isinstance(error, bundles.BundleInvalid) and error.check == "limits"
    assert_nothing_imported(other)
    monkeypatch.undo()

    def too_many(entries: dict[str, bytes], manifest: dict[str, Any]) -> None:
        manifest["videos"] = manifest["videos"] * 201

    other2, error2 = import_into_fresh_root(tmp_path, rewrite(bundle, tmp_path / "many.welepack", too_many), "other2")
    assert isinstance(error2, bundles.BundleInvalid) and error2.check == "manifest"  # at most 200 videos


def refresh_listing(entries: dict[str, bytes], manifest: dict[str, Any]) -> None:
    """Make bundle.json describe the (edited) entries again, so only the intended check can fail."""
    import hashlib

    for video in manifest["videos"]:
        for item in video["files"]:
            item["sha256"] = hashlib.sha256(entries[item["path"]]).hexdigest()
            item["size_bytes"] = len(entries[item["path"]])


def test_a_bad_manifest_a_bad_artifact_and_a_non_zip_are_rejected(tmp_path: Path, good_bundle: tuple[Path, str]) -> None:
    bundle, vid = good_bundle

    def no_format(entries: dict[str, bytes], manifest: dict[str, Any]) -> None:
        manifest["format"] = "zip"

    def broken_artifact(entries: dict[str, bytes], manifest: dict[str, Any]) -> None:
        name = next(n for n in entries if "/artifacts/asr_segments/" in n)
        envelope = json.loads(entries[name])
        envelope["artifact_type"] = "not_a_real_type"
        entries[name] = json.dumps(envelope).encode()
        refresh_listing(entries, manifest)

    def other_video(entries: dict[str, bytes], manifest: dict[str, Any]) -> None:
        name = next(n for n in entries if "/artifacts/asr_segments/" in n)
        envelope = json.loads(entries[name])
        envelope["video_id"] = "99999999-9999-4999-8999-999999999999"
        entries[name] = json.dumps(envelope).encode()
        refresh_listing(entries, manifest)

    notzip = tmp_path / "plain.welepack"
    notzip.write_text("not a zip", encoding="utf-8")
    for source, check in ((rewrite(bundle, tmp_path / "a.welepack", no_format), "manifest"),
                          (rewrite(bundle, tmp_path / "b.welepack", broken_artifact), "artifacts"),
                          (rewrite(bundle, tmp_path / "c.welepack", other_video), "artifacts"), (notzip, "manifest")):
        other, error = import_into_fresh_root(tmp_path, source)
        assert isinstance(error, bundles.BundleInvalid) and error.check == check, error
        assert_nothing_imported(other)
        shutil.rmtree(tmp_path / "other")


# Round trip between two data roots ------------------------------------------------------------------------------

def test_a_bundle_round_trip_gives_the_same_answers(tmp_path: Path, qdrant: QdrantServer) -> None:  # noqa: F811
    if qdrant_exe() is None:
        pytest.skip("Qdrant is not installed")
    from retrieval_helpers import hybrid_ids  # noqa: PLC0415  (below)

    a_settings = make_settings(tmp_path / "a", qdrant.url)
    a = prepare_storage(a_settings).resolver
    worker_a = make_worker(a_settings, a, qdrant)
    vid = "55555555-5555-4555-8555-555555555555"
    insert_video(a, vid, "Gradient descent")
    seed_lecture(a, vid)
    with closing(connect(a.db_path)) as conn:
        job_id = jobs.create_rerun(conn, vid, "pivot_translation")
    assert run_next(worker_a, job_id) == "succeeded"
    (ready,) = sql(a, "SELECT * FROM videos")
    assert ready["status"] == "ready"

    # Export through the job, the way the API does.
    bundle_id = bundles.new_bundle_id()
    with closing(connect(a.db_path)) as conn:
        conn.execute("INSERT INTO jobs (job_id, job_type, status, params, created_at) VALUES ('99999999-9999-4999-8999-999999999999', 'bundle_export', 'queued', ?, ?)",
                     (json.dumps({"bundle_id": bundle_id, "video_ids": [vid], "include_originals": True}), "2026-11-08T10:00:00.000Z"))
        conn.commit()
    assert run_next(worker_a) == "succeeded"
    bundle = a.physical(bundles.logical_bundle(bundle_id))
    assert bundle.is_file()
    with zipfile.ZipFile(bundle) as zf:
        assert not any(n.endswith(".wav") for n in zf.namelist())  # no audio, no vectors
        assert json.loads(zf.read("bundle.json"))["videos"][0]["files"]

    # Import into a second data root with its own Qdrant, through the intake and the job.
    import tempfile

    short = Path(tempfile.mkdtemp(prefix="wq"))  # Qdrant on Windows needs a short storage path
    second = QdrantServer(short)
    try:
        b_settings = make_settings(tmp_path / "b", second.url)
        b = prepare_storage(b_settings).resolver
        worker_b = make_worker(b_settings, b, second)
        staged = b.physical("local-storage/staging/intake-1/incoming.part")
        staged.parent.mkdir(parents=True)
        shutil.copy(bundle, staged)
        with closing(connect(b.db_path)) as conn:
            conn.execute("INSERT INTO intakes (intake_id, source_type, original_filename, staging_path, state) VALUES ('intake-1', 'bundle', 'lib.welepack', ?, 'verifying')",
                         ("local-storage/staging/intake-1/incoming.part",))
            conn.execute("INSERT INTO jobs (job_id, job_type, status, params, created_at) VALUES ('88888888-8888-4888-8888-888888888888', 'bundle_import', 'queued', '{\"intake_id\": \"intake-1\"}', '2026-11-08T10:00:00.000Z')")
            conn.commit()
        assert run_next(worker_b) == "succeeded"
        (imported,) = sql(b, "SELECT * FROM videos")
        assert imported["video_id"] == vid and imported["status"] == "indexing"
        assert not staged.exists() and sql(b, "SELECT state FROM intakes")[0]["state"] == "registered"
        stages = {r["stage"] for r in sql(b, "SELECT stage FROM job_stages")}
        assert not stages & {"probe", "audio_extract", "vad_lid", "asr", "ocr", "frame_gating", "visual_description"}  # no heavy processing
        assert run_next(worker_b) == "succeeded"  # the embedding job queued by the import
        (done,) = sql(b, "SELECT * FROM videos")
        assert done["status"] == "ready" and done["record_count"] == ready["record_count"]
        translation: FakeTranslation = worker_b.translation_backends  # type: ignore[attr-defined]
        assert translation.calls == []  # nothing was translated again: the pivot artifact came along

        # The same questions give the same answers: same ranked records from both indexes, and the same records artifact.
        store_a, store_b = ArtifactStore(a), ArtifactStore(b)
        assert store_a.read_data(vid, "records") == store_b.read_data(vid, "records")
        client_a, client_b = qdrant.client(), second.client()
        try:
            for question in ("What is said about the learning rate?", "gradient descent", "अब हम एक उदाहरण देखते हैं", "Bye."):
                ranked_a, ranked_b = hybrid_ids(client_a, vid, question), hybrid_ids(client_b, vid, question)
                assert ranked_a and sorted(ranked_a) == sorted(ranked_b) and ranked_a[:3] == ranked_b[:3], question  # (ties may swap)
        finally:
            client_a.close()
            client_b.close()
        assert b.physical(f"local-storage/videos/{vid}/source.mp4").read_bytes() == a.physical(f"local-storage/videos/{vid}/source.mp4").read_bytes()
    finally:
        second.stop()
        shutil.rmtree(short, ignore_errors=True)


# Storage accounting ---------------------------------------------------------------------------------------------

def test_usage_is_measured_per_class_and_scanned(storage: PathResolver) -> None:
    vid = "66666666-6666-4666-8666-666666666666"
    ready_lecture(storage, vid)
    storage.physical(f"local-storage/audio/{vid}").mkdir(parents=True, exist_ok=True)
    storage.physical(f"local-storage/audio/{vid}/speech_16k_mono.wav").write_bytes(b"a" * 1000)
    with closing(connect(storage.db_path)) as conn:
        assert usage.scan_all(conn, storage) == 1
        rows = {r["asset_class"]: r["bytes"] for r in conn.execute("SELECT * FROM storage_usage")}
    assert set(rows) == set(usage.CLASSES) and rows["audio"] == 1000 and rows["source"] > 0 and rows["artifacts"] > rows["source"]
    assert rows["playback"] == 1  # playback.mp4 only (seed writes one byte)


def test_default_budget_and_warning_events_at_80_and_95_percent(storage: PathResolver) -> None:
    assert usage.default_budget_gb(1000 * GB) == 700 and usage.default_budget_gb(99 * GB) == 60 and usage.default_budget_gb(5 * GB) == 10
    vid = "77777777-7777-4777-8777-777777777777"
    ready_lecture(storage, vid)
    with closing(connect(storage.db_path)) as conn:
        app_settings.set_values(conn, {"storage_budget_gb": 10})
        budget = 10 * GB

        def set_used(fraction: float) -> None:
            conn.execute("DELETE FROM storage_usage")
            conn.execute("INSERT INTO storage_usage (video_id, asset_class, bytes) VALUES (?, 'source', ?)", (vid, int(budget * fraction)))
            conn.commit()

        def warnings() -> list[str]:
            return [json.loads(r["data"])["level"] for r in conn.execute("SELECT data FROM job_events WHERE event_type = 'storage_warning' ORDER BY event_id")]

        set_used(0.5)
        assert usage.summary(conn, storage)["level"] == "ok" and usage.check_warning(conn, storage) is None
        set_used(0.81)
        assert usage.summary(conn, storage)["level"] == "warn" and usage.check_warning(conn, storage) == "warn"
        assert usage.check_warning(conn, storage) is None  # announced once per level
        set_used(0.96)
        assert usage.summary(conn, storage)["level"] == "critical" and usage.check_warning(conn, storage) == "critical"
        assert warnings() == ["warn", "critical"]
        set_used(0.2)
        usage.check_warning(conn, storage)
        set_used(0.85)
        assert usage.check_warning(conn, storage) == "warn"  # re-armed after it dropped
        s = usage.summary(conn, storage)
        validate("api.schema.json", "StorageSummary", s)
        assert s["top_videos"][0]["title"] == "Gradient descent"


def test_the_daily_scan_measures_and_expires(storage: PathResolver, settings: Settings) -> None:
    vid = "88888888-8888-4888-8888-888888888880"
    ready_lecture(storage, vid)
    worker = Worker(settings, storage, registry=StageRegistry(), worker_id="w", sampler=None)
    old = bundles.new_bundle_id()
    path = storage.physical(bundles.logical_bundle(old))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"zip")
    with closing(connect(storage.db_path)) as conn:
        conn.execute("INSERT INTO jobs (job_id, job_type, status, params, created_at) VALUES ('aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa', 'bundle_export', 'succeeded', ?, '2020-01-01T00:00:00.000Z')",
                     (json.dumps({"bundle_id": old, "video_ids": [vid], "include_originals": False}),))
        conn.commit()
        (row,) = bundles.list_exports(conn, storage)
        assert row["status"] == "expired" and row["download_url"] is None  # seven days are long past
    maintenance = Maintenance(worker)
    assert maintenance.tick(now=0.0) is True
    assert not path.exists() and sql(storage, "SELECT COUNT(*) AS n FROM storage_usage")[0]["n"] == 5
    assert maintenance.tick(now=100.0) is False and maintenance.tick(now=86_401.0) is True  # once a day


# Reclaim --------------------------------------------------------------------------------------------------------

def make_mp4(path: Path, hertz: int = 440) -> None:
    ffmpeg = find_executable("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is not installed")
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ffmpeg), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=2",
                    "-f", "lavfi", "-i", f"sine=frequency={hertz}:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(path)], check=True, capture_output=True, timeout=60)


def reclaim_library(storage: PathResolver, with_files: bool = True) -> list[str]:
    """Two Ready videos: one remuxed (an MKV-like original with a playback.mp4), one that plays its original."""
    ids = ["bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbb1", "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbb2"]
    for i, vid in enumerate(ids):
        ready_lecture(storage, vid, f"Lecture {i + 1}")
        folder = f"local-storage/videos/{vid}"
        make_mp4(storage.physical(f"{folder}/source.mp4"), 440 + 100 * i)
        if i == 0:
            shutil.copy(storage.physical(f"{folder}/source.mp4"), storage.physical(f"{folder}/playback.mp4"))
        with closing(connect(storage.db_path)) as conn:
            conn.execute("UPDATE videos SET playback_strategy = ?, playback_path = ?, duration_s = 2, width = 160, height = 120, has_audio = 1,"
                         " audio_codec = 'aac', sha256 = ?, size_bytes = ?, audio_path = ? WHERE video_id = ?",
                         ("remux" if i == 0 else "original", f"{folder}/playback.mp4" if i == 0 else None, __import__("hashlib").sha256(
                             storage.physical(f"{folder}/source.mp4").read_bytes()).hexdigest(),
                          storage.physical(f"{folder}/source.mp4").stat().st_size,
                          f"local-storage/audio/{vid}/speech_16k_mono.wav", vid))
            conn.commit()
        storage.physical(f"local-storage/audio/{vid}").mkdir(parents=True, exist_ok=True)
        storage.physical(f"local-storage/audio/{vid}/speech_16k_mono.wav").write_bytes(b"w" * 4000)
    return ids


def disk_bytes(storage: PathResolver) -> int:
    return sum(usage.tree_bytes(storage.physical(f"local-storage/{d}")) for d in ("videos", "audio", "frames", "artifacts", "staging", "bundles", "tmp"))


def test_every_reclaim_action_frees_exactly_the_bytes_it_reported(storage: PathResolver) -> None:
    ids = reclaim_library(storage)
    store = ArtifactStore(storage)
    store.write(video_id=ids[0], artifact_type="ocr", data={"frames": []})  # an old result that the next write supersedes
    store.write(video_id=ids[0], artifact_type="ocr", data={"frames": [{"frame_id": "kf_00001", "engine": "surya", "full_text": "x", "language": "en",
                                                                         "script": "Latn", "lines": [], "cross_check": None}]})
    frames = storage.physical(f"local-storage/frames/{ids[0]}")
    (frames / "kf_00099_000099000.png").write_bytes(b"old frame set" * 10)  # not in the current frames artifact
    staging = storage.physical("local-storage/staging/old-intake")
    staging.mkdir(parents=True)
    (staging / "incoming.part").write_bytes(b"s" * 500)
    leftover = storage.tmp_dir / "left.part"
    leftover.write_bytes(b"t" * 300)
    import os
    import time

    os.utime(leftover, (time.time() - 7200, time.time() - 7200))
    (storage.tmp_dir / "fresh.part").write_bytes(b"f" * 50)  # younger than an hour: a job may be writing it
    bundle = storage.physical(bundles.logical_bundle(bundles.new_bundle_id()))
    bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle.write_bytes(b"b" * 700)

    with closing(connect(storage.db_path)) as conn:
        suggestions = {s["action"]: s for s in reclaim.suggestions(conn, storage)}
        assert list(suggestions) == ["delete_superseded", "empty_temporary", "delete_asr_audio", "delete_remux_copies", "archive_originals"]
        for s in suggestions.values():
            validate("api.schema.json", "ReclaimSuggestion", s)
        assert suggestions["archive_originals"]["requires_archive_root"] is True
        assert suggestions["archive_originals"]["video_ids"] == [ids[0]]  # only the video with a playback copy
        assert suggestions["delete_remux_copies"]["video_ids"] == [ids[0]]
        assert suggestions["delete_asr_audio"]["bytes"] == 8000
        for action in ("delete_superseded", "empty_temporary", "delete_asr_audio", "delete_remux_copies"):
            before = disk_bytes(storage)
            result = reclaim.run_action(conn, storage, action)
            assert result.freed_bytes == suggestions[action]["bytes"] > 0, action
            assert before - disk_bytes(storage) == result.freed_bytes, action  # the disk really lost those bytes
    assert (storage.tmp_dir / "fresh.part").exists() and not leftover.exists() and not bundle.exists() and not staging.exists()
    assert sql(storage, "SELECT COUNT(*) AS n FROM stage_artifacts WHERE is_current = 0")[0]["n"] == 0
    assert not (frames / "kf_00099_000099000.png").exists() and any(frames.glob("kf_00001_*"))
    # Run again: nothing left to free. Archiving is no longer offered for the video whose playback copy was just deleted.
    with closing(connect(storage.db_path)) as conn:
        assert reclaim.suggestions(conn, storage) == []


def api_for(settings: Settings) -> TestClient:
    app = create_app(settings, guard=OfflineGuard(enabled=True, db_path=PathResolver.from_settings(settings).db_path))
    return TestClient(app, base_url=API_BASE)


def test_every_video_stays_playable_after_the_reclaim_actions(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    storage = prepare_storage(settings).resolver
    ids = reclaim_library(storage)
    archive = tmp_path / "archive"
    archive.mkdir()
    with closing(connect(storage.db_path)) as conn:
        app_settings.set_values(conn, {"archive_root": str(archive)})
        for action in ("delete_remux_copies", "delete_asr_audio"):
            reclaim.run_action(conn, storage, action)
    assert not storage.physical(f"local-storage/videos/{ids[0]}/playback.mp4").exists()
    with api_for(settings) as client:
        for vid in ids:
            response = client.get(f"/media/videos/{vid}/play", headers={"Range": "bytes=0-99"})
            assert response.status_code == 206 and len(response.content) == 100, (vid, response.text[:200])  # re-made on demand
        assert storage.physical(f"local-storage/videos/{ids[0]}/playback.mp4").is_file()
        with closing(connect(storage.db_path)) as conn:
            reclaim.run_action(conn, storage, "archive_originals")
        assert not storage.physical(f"local-storage/videos/{ids[0]}/source.mp4").exists()
        assert (archive / "videos" / ids[0] / "source.mp4").is_file()
        assert sql(storage, "SELECT original_location FROM videos WHERE video_id = ?", ids[0])[0]["original_location"] == "archive"
        assert client.get(f"/media/videos/{ids[0]}/play", headers={"Range": "bytes=0-9"}).status_code == 206  # still plays
        assert client.get(f"/media/videos/{ids[1]}/play", headers={"Range": "bytes=0-9"}).status_code == 206  # its original plays directly


def test_archiving_checks_the_copy_and_keeps_the_hash(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    storage = prepare_storage(settings).resolver
    ids = reclaim_library(storage)
    archive = tmp_path / "archive"
    archive.mkdir()
    with closing(connect(storage.db_path)) as conn:
        from wele.errors import WeleError

        with pytest.raises(WeleError) as no_root:
            reclaim.run_action(conn, storage, "archive_originals")
        assert no_root.value.code == "E_CONFLICT"
        app_settings.set_values(conn, {"archive_root": str(archive)})
        sha = conn.execute("SELECT sha256 FROM videos WHERE video_id = ?", (ids[0],)).fetchone()["sha256"]
        result = reclaim.run_action(conn, storage, "archive_originals")
        assert result.video_ids == [ids[0]] and result.freed_bytes > 0
        assert conn.execute("SELECT sha256 FROM videos WHERE video_id = ?", (ids[0],)).fetchone()["sha256"] == sha  # duplicates are still caught
        row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (ids[0],)).fetchone()
        assert original_file(storage, row, conn) == archive / "videos" / ids[0] / "source.mp4"
        archive.rename(tmp_path / "unplugged")
        with pytest.raises(ArchiveUnavailableError):
            original_file(storage, row, conn)


def test_a_rerun_with_the_archive_disconnected_fails_with_e_archive_unavailable(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    storage = prepare_storage(settings).resolver
    ids = reclaim_library(storage)
    archive = tmp_path / "archive"
    archive.mkdir()
    with closing(connect(storage.db_path)) as conn:
        app_settings.set_values(conn, {"archive_root": str(archive)})
        reclaim.run_action(conn, storage, "archive_originals")
        conn.execute("UPDATE videos SET status = 'ready' WHERE video_id = ?", (ids[0],))
        conn.execute("DELETE FROM stage_artifacts WHERE video_id = ? AND artifact_type = 'probe'", (ids[0],))
        conn.commit()
    archive.rename(tmp_path / "unplugged")
    worker = make_worker(settings, storage, builtin=True)
    with closing(connect(storage.db_path)) as conn:
        job_id = jobs.create_rerun(conn, ids[0], "probe")
    assert run_next(worker, job_id) == "failed"
    (job,) = sql(storage, "SELECT * FROM jobs WHERE job_id = ?", job_id)
    assert job["error_code"] == "E_ARCHIVE_UNAVAILABLE" and "archive" in job["error_message"].lower()
    (tmp_path / "unplugged").rename(tmp_path / "archive")  # reconnected: the same re-run now works
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE jobs SET status = 'cancelled' WHERE job_id = ?", (job_id,))
        job2 = jobs.create_rerun(conn, ids[0], "probe")
    run_next(worker, job2)  # the later stages need Qdrant, which this test does not start; the probe is what matters
    assert sql(storage, "SELECT status FROM job_stages WHERE job_id = ? AND stage = 'probe'", job2)[0]["status"] == "succeeded"


def test_reclaim_runs_as_a_job(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    storage = prepare_storage(settings).resolver
    reclaim_library(storage)
    worker = make_worker(settings, storage)
    with api_for(settings) as client:
        response = client.post("/api/v1/storage/reclaim", json={"action": "delete_asr_audio"})
        assert response.status_code == 202, response.text
        validate("api.schema.json", "Job", response.json())
        assert client.post("/api/v1/storage/reclaim", json={"action": "archive_originals"}).status_code == 409  # no archive folder
        assert client.post("/api/v1/storage/reclaim", json={"action": "format_disk"}).status_code == 422
        assert run_next(worker, response.json()["job_id"]) == "succeeded"
        (job,) = sql(storage, "SELECT params, status FROM jobs WHERE job_type = 'storage_reclaim' AND status = 'succeeded'")
        assert json.loads(job["params"])["result"]["freed_bytes"] == 8000
        body = client.get("/api/v1/storage").json()
        validate("api.schema.json", "StorageSummary", body)
        assert body["by_class"]["audio"] == 0 and body["by_class"]["source"] > 0


# API ------------------------------------------------------------------------------------------------------------

def test_bundle_export_api(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    storage = prepare_storage(settings).resolver
    vid = "cccccccc-cccc-4ccc-8ccc-ccccccccccc1"
    ready_lecture(storage, vid)
    queued = "cccccccc-cccc-4ccc-8ccc-ccccccccccc2"
    insert_video(storage, queued, "Not ready")
    worker = make_worker(settings, storage)
    with api_for(settings) as client:
        assert client.post("/api/v1/bundles/exports", json={"video_ids": [], "include_originals": False}).status_code == 422
        assert client.post("/api/v1/bundles/exports", json={"video_ids": ["dddddddd-dddd-4ddd-8ddd-dddddddddddd"], "include_originals": False}).status_code == 404
        assert client.post("/api/v1/bundles/exports", json={"video_ids": [queued], "include_originals": False}).status_code == 409
        response = client.post("/api/v1/bundles/exports", json={"video_ids": [vid], "include_originals": True})
        assert response.status_code == 202, response.text
        created = response.json()
        validate("api.schema.json", "BundleExport", created)
        assert created["status"] == "building" and created["download_url"] is None and created["video_count"] == 1
        assert client.delete(f"/api/v1/bundles/exports/{created['bundle_id']}").status_code == 409  # still building
        assert client.get(f"/media/bundles/{created['bundle_id']}").status_code == 404
        assert run_next(worker, created["job_id"]) == "succeeded"
        (listed,) = client.get("/api/v1/bundles/exports").json()
        validate("api.schema.json", "BundleExport", listed)
        assert listed["status"] == "ready" and listed["size_bytes"] > 0 and listed["download_url"] == f"/media/bundles/{created['bundle_id']}"
        download = client.get(listed["download_url"])
        assert download.status_code == 200 and download.headers["content-type"] == "application/zip"
        assert "attachment" in download.headers["content-disposition"]
        with zipfile.ZipFile(storage.physical(bundles.logical_bundle(created["bundle_id"]))) as zf:
            assert zf.read("bundle.json") and zipfile.ZipFile.testzip(zf) is None
        assert client.get(listed["download_url"], headers={"Range": "bytes=0-3"}).status_code == 206
        assert client.delete(f"/api/v1/bundles/exports/{created['bundle_id']}").status_code == 204
        assert client.get("/api/v1/bundles/exports").json() == []
        assert client.delete(f"/api/v1/bundles/exports/{created['bundle_id']}").status_code == 404
        assert client.get(f"/media/bundles/{created['bundle_id']}").status_code == 404
        assert client.get("/media/bundles/not-an-id").status_code == 404


def test_archive_folder_setting_is_checked(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    prepare_storage(settings)
    folder = tmp_path / "drive"
    folder.mkdir()
    with api_for(settings) as client:
        assert client.patch("/api/v1/settings", json={"archive_root": "relative/path"}).status_code == 422
        assert client.patch("/api/v1/settings", json={"archive_root": str(tmp_path / "missing")}).status_code == 422
        assert client.patch("/api/v1/settings", json={"archive_root": str(settings.data_root / "inside")}).status_code == 422
        ok = client.patch("/api/v1/settings", json={"archive_root": str(folder)})
        assert ok.status_code == 200 and ok.json()["archive_root"] == str(folder)
        assert client.patch("/api/v1/settings", json={"archive_root": None}).json()["archive_root"] is None
        assert client.get("/api/v1/storage/reclaim-suggestions").json() == []
        assert client.get("/api/v1/storage").json()["budget_bytes"] >= 10 * GB  # the default budget was chosen on first use


def test_fake_embeddings_are_deterministic() -> None:
    assert fake_embedding("same").dense == fake_embedding("same").dense  # (the round trip relies on it)


def test_an_archived_original_still_counts_as_present_for_the_audit(tmp_path: Path) -> None:
    from wele.vectordb.audit import _exists

    settings = make_settings(tmp_path)
    storage = prepare_storage(settings).resolver
    ids = reclaim_library(storage)
    archive = tmp_path / "archive"
    archive.mkdir()
    logical = f"local-storage/videos/{ids[0]}/source.mp4"
    with closing(connect(storage.db_path)) as conn:
        app_settings.set_values(conn, {"archive_root": str(archive)})
        reclaim.run_action(conn, storage, "archive_originals")
    assert _exists(storage, logical)  # the verified copy counts, even with the drive unplugged
    archive.rename(tmp_path / "unplugged")
    assert _exists(storage, logical)
    assert not _exists(storage, f"local-storage/videos/{ids[0]}/missing.mp4")
    assert not _exists(storage, f"local-storage/videos/{ids[1]}/source.mp4.gone")


def test_a_reclaimed_remux_copy_still_counts_as_present_for_the_audit(tmp_path: Path) -> None:
    """delete_remux_copies removes playback.mp4 on purpose (it is re-made on the next play); the audit and
    `wele index rebuild` must not treat that as a broken video_ref."""
    from wele.vectordb.audit import _exists

    settings = make_settings(tmp_path)
    storage = prepare_storage(settings).resolver
    ids = reclaim_library(storage)
    (remuxed,) = [r["video_id"] for r in sql(storage, "SELECT video_id FROM videos WHERE playback_strategy = 'remux'")][:1]
    playback = f"local-storage/videos/{remuxed}/playback.mp4"
    with closing(connect(storage.db_path)) as conn:
        reclaim.run_action(conn, storage, "delete_remux_copies")
    assert not storage.physical(playback).exists()
    assert _exists(storage, playback)  # its original is here: re-made on demand
    storage.physical(f"local-storage/videos/{remuxed}/source.mp4").unlink()
    assert not _exists(storage, playback)  # nothing to re-make it from
    assert ids


def test_a_video_with_no_speech_is_listed_with_its_slide_text_languages(storage: PathResolver) -> None:
    """bundle.json needs at least one language; a silent lecture is listed by its slide text, not as English."""
    vid = "66666666-6666-4666-8666-666666666666"
    ready_lecture(storage, vid)
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE videos SET language_shares = NULL, primary_language = NULL WHERE video_id = ?", (vid,))
        conn.commit()
    (row,) = sql(storage, "SELECT * FROM videos WHERE video_id = ?", vid)
    ocr = ArtifactStore(storage).read_data(vid, "ocr") or {}
    expected = sorted({f["language"] for f in ocr["frames"] if f.get("full_text") and f["language"] in ("en", "hi", "ta", "ml")})
    assert expected and sorted(bundles._languages(row, ArtifactStore(storage))) == expected
    assert bundles._languages(row) == ["en"]  # no artifacts to look at: the schema's placeholder
    assert bundles._primary_language(None, ["ta"]) is None  # an imported silent video has no spoken language
    assert bundles._primary_language({"en": 0.2, "hi": 0.8}, ["en", "hi"]) == "hi"


# Bundles from someone else: paths and sizes are not taken on trust ------------------------------------------------

def _edit_envelope(entries: dict[str, bytes], manifest: dict[str, Any], name: str, change: Callable[[dict[str, Any]], None]) -> None:
    """Change one artifact inside a bundle and keep bundle.json's size and SHA-256 for it correct, as a hostile author would."""
    import hashlib

    envelope = json.loads(entries[name])
    change(envelope)
    entries[name] = json.dumps(envelope).encode()
    for video in manifest["videos"]:
        for entry in video["files"]:
            if entry["path"] == name:
                entry["size_bytes"], entry["sha256"] = len(entries[name]), hashlib.sha256(entries[name]).hexdigest()


def test_a_bundle_cannot_point_a_video_at_another_videos_files(tmp_path: Path, good_bundle: tuple[Path, str]) -> None:
    bundle, vid = good_bundle
    victim = "99999999-9999-4999-8999-999999999999"

    def aim_playback_at_the_victim(entries: dict[str, bytes], manifest: dict[str, Any]) -> None:
        def change(envelope: dict[str, Any]) -> None:
            envelope["data"]["video"]["playback_path"] = f"local-storage/videos/{victim}/source.mkv"  # valid for the schema
        _edit_envelope(entries, manifest, f"videos/{vid}/manifest.json", change)

    other, error = import_into_fresh_root(tmp_path, rewrite(bundle, tmp_path / "alias.welepack", aim_playback_at_the_victim))
    assert isinstance(error, bundles.BundleInvalid) and error.check == "artifacts" and "outside" in error.detail
    assert_nothing_imported(other)

    def aim_a_frame_at_the_victim(entries: dict[str, bytes], manifest: dict[str, Any]) -> None:
        name = next(n for n in entries if n.startswith(f"videos/{vid}/artifacts/frames/"))

        def change(envelope: dict[str, Any]) -> None:
            envelope["data"]["frames"][0]["image_ref"] = f"local-storage/frames/{victim}/kf_00001_000010000.png"
        _edit_envelope(entries, manifest, name, change)

    other, error = import_into_fresh_root(tmp_path, rewrite(bundle, tmp_path / "frame.welepack", aim_a_frame_at_the_victim), "third")
    assert isinstance(error, bundles.BundleInvalid) and error.check == "artifacts"
    assert_nothing_imported(other)


def test_a_bundle_larger_than_the_free_space_or_with_a_huge_json_entry_is_refused(
    tmp_path: Path, good_bundle: tuple[Path, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle, _vid = good_bundle
    with zipfile.ZipFile(bundle) as zf:
        with pytest.raises(bundles.BundleInvalid) as full:
            bundles.validate_bundle(zf, free_bytes=10)
        assert full.value.check == "limits" and "free" in full.value.detail
        monkeypatch.setattr(bundles, "MAX_JSON_BYTES", 16)  # every artifact is larger than this
        with pytest.raises(bundles.BundleInvalid) as huge:
            bundles.validate_bundle(zf)
        assert huge.value.check == "limits" and "JSON entry" in huge.value.detail


def test_notes_travel_in_a_bundle_only_when_asked(tmp_path: Path, storage: PathResolver) -> None:
    """ADR-0025: personal notes stay out of a bundle unless "Include my notes" is ticked."""
    from wele.storage import notes as video_notes

    vid = "77777777-7777-4777-8777-777777777777"
    ready_lecture(storage, vid)
    with closing(connect(storage.db_path)) as conn:
        video_notes.create_note(conn, vid, {"note_id": "abc-123", "t_seconds": 12.0, "text": "my private thought", "quote": "slope"})
        conn.commit()
    plain = export(storage, [vid])
    with zipfile.ZipFile(plain) as zf:
        assert not any(n.endswith("notes.json") for n in zf.namelist())
        assert all(b"my private thought" not in zf.read(n) for n in zf.namelist())
    with_notes = bundles.export_bundle(storage, bundles.new_bundle_id(), [vid], False, include_notes=True)
    with zipfile.ZipFile(with_notes) as zf:
        manifest = json.loads(zf.read("bundle.json"))
        validate("bundle.schema.json", None, manifest)
        assert f"videos/{vid}/notes.json" in zf.namelist()
    other, report = import_into_fresh_root(tmp_path, with_notes)
    assert isinstance(report, bundles.ImportReport) and report.imported == [vid]
    (note,) = sql(other, "SELECT * FROM video_notes")
    assert note["note_id"] == "abc-123" and note["text"] == "my private thought" and note["quote"] == "slope" and note["video_id"] == vid
