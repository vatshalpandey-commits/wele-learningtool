from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing

import pytest

from wele import ids
from wele.contracts.validate import ContractViolation, validate
from wele.storage import artifacts as art
from wele.storage.artifacts import ArtifactStore, params_hash
from wele.storage.db import connect
from wele.storage.paths import PathResolver

PROBE = {
    "duration_s": 61.5, "container": "matroska,webm", "size_bytes": 1234,
    "video": {"codec": "h264", "width": 1920, "height": 1080, "fps": 30.0},
    "audio": {"codec": "aac", "channels": 2, "sample_rate": 48000}, "playback_strategy": "remux",
}
SEGMENTS = {"segments": [{"segment_id": "s_00001", "start": 0.0, "end": 2.0, "language": "en", "script": "Latn",
                          "text": "hello", "engine": "whisper", "confidence": 0.9}]}


@pytest.fixture
def store(storage: PathResolver) -> ArtifactStore:
    return ArtifactStore(storage)


def test_ids_are_deterministic() -> None:
    sha = "ab" * 32
    assert ids.video_id_for(sha) == ids.video_id_for(sha) != ids.video_id_for("cd" * 32)
    assert ids.is_uuid(ids.video_id_for(sha))
    rid = ids.record_id_for(ids.video_id_for(sha), "audio_transcript", 12.3004, 0)
    assert rid == ids.record_id_for(ids.video_id_for(sha), "audio_transcript", 12.3, 0)  # rounded to ms
    assert rid != ids.record_id_for(ids.video_id_for(sha), "audio_transcript", 12.3, 1)
    with pytest.raises(ValueError):
        ids.video_id_for("ABC")


def test_params_hash_is_canonical() -> None:
    assert params_hash({"a": 1, "b": [1, 2]}) == params_hash({"b": [1, 2], "a": 1})
    assert params_hash({"a": 1}) != params_hash({"a": 2})
    assert re.fullmatch(r"[0-9a-f]{64}", params_hash(None)) and params_hash(None) == params_hash({})


def test_write_validates_renames_registers_and_updates_the_manifest(
    store: ArtifactStore, storage: PathResolver, make_video: Callable[..., str]
) -> None:
    video_id = make_video()
    info = store.write(video_id=video_id, artifact_type="probe", data=PROBE, params={"x": 1})
    assert re.fullmatch(rf"local-storage/artifacts/{video_id}/probe/\d{{8}}T\d{{6}}Z_{info.artifact_id[:8]}\.json", info.path)
    envelope = json.loads(storage.physical(info.path).read_text("utf-8"))
    validate("stage_artifacts.schema.json", None, envelope)
    assert envelope["data"] == PROBE and envelope["producer"]["params_hash"] == params_hash({"x": 1})
    assert list(storage.tmp_dir.iterdir()) == [], "written through tmp/, nothing left behind"
    with closing(connect(storage.db_path)) as conn:
        row = conn.execute("SELECT * FROM stage_artifacts WHERE artifact_id = ?", (info.artifact_id,)).fetchone()
    assert (row["is_current"], row["sha256"], row["size_bytes"]) == (1, info.sha256, info.size_bytes)
    assert info.size_bytes == storage.physical(info.path).stat().st_size

    manifest = json.loads(storage.physical(f"local-storage/artifacts/{video_id}/manifest.json").read_text("utf-8"))
    validate("stage_artifacts.schema.json", None, manifest)
    assert manifest["artifact_type"] == "manifest"
    assert manifest["data"]["current"]["probe"] == {"artifact_id": info.artifact_id, "path": info.path, "sha256": info.sha256}
    assert manifest["data"]["video"]["original_path"] == f"local-storage/videos/{video_id}/source.mp4"


def test_an_invalid_artifact_writes_nothing(store: ArtifactStore, storage: PathResolver, make_video: Callable[..., str]) -> None:
    video_id = make_video()
    with pytest.raises(ContractViolation):
        store.write(video_id=video_id, artifact_type="probe", data={**PROBE, "duration_s": 0})
    with pytest.raises(ContractViolation):
        store.write(video_id=video_id, artifact_type="probe", data=PROBE, variant="hi")  # only translations have a variant
    assert not (storage.data_root / "artifacts" / video_id).exists()
    assert store.current(video_id, "probe") is None


def test_a_new_artifact_supersedes_the_old_one(store: ArtifactStore, storage: PathResolver, make_video: Callable[..., str]) -> None:
    video_id = make_video()
    first = store.write(video_id=video_id, artifact_type="probe", data=PROBE)
    second = store.write(video_id=video_id, artifact_type="probe", data={**PROBE, "duration_s": 62.0})
    assert store.current(video_id, "probe").artifact_id == second.artifact_id  # type: ignore[union-attr]
    assert storage.physical(first.path).is_file(), "old artifacts are kept until cleanup"
    with closing(connect(storage.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM stage_artifacts WHERE is_current = 1").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM stage_artifacts").fetchone()[0] == 2


def test_variants_are_current_independently(store: ArtifactStore, make_video: Callable[..., str]) -> None:
    video_id = make_video()
    lines = {"target_language": "hi", "lines": []}
    hi = store.write(video_id=video_id, artifact_type="transcript_translation", variant="hi", data=lines)
    ta = store.write(video_id=video_id, artifact_type="transcript_translation", variant="ta", data={**lines, "target_language": "ta"})
    assert store.current(video_id, "transcript_translation", "hi").artifact_id == hi.artifact_id  # type: ignore[union-attr]
    assert store.current(video_id, "transcript_translation", "ta").artifact_id == ta.artifact_id  # type: ignore[union-attr]


def test_everything_built_from_a_superseded_artifact_goes_stale(store: ArtifactStore, make_video: Callable[..., str]) -> None:
    video_id = make_video()
    probe = store.write(video_id=video_id, artifact_type="probe", data=PROBE)
    asr = store.write(video_id=video_id, artifact_type="asr_segments", data=SEGMENTS, inputs=[probe.artifact_id])
    store.write(video_id=video_id, artifact_type="pivot", data={"items": []}, inputs=[asr.artifact_id])
    other = store.write(video_id=video_id, artifact_type="frames", data={"gating": {"interval_s": 2, "scene_detector": "x"}, "frames": []})
    store.write(video_id=video_id, artifact_type="probe", data={**PROBE, "duration_s": 99.0})  # the probe is re-run
    assert store.current(video_id, "asr_segments") is None and store.current(video_id, "pivot") is None
    assert store.current(video_id, "frames").artifact_id == other.artifact_id  # type: ignore[union-attr]


def test_matching_finds_only_a_non_stale_artifact(store: ArtifactStore, storage: PathResolver, make_video: Callable[..., str]) -> None:
    video_id = make_video()
    info = store.write(video_id=video_id, artifact_type="asr_segments", data=SEGMENTS, model_ref="asr.whisper-large-v3@abcdef123456",
                       params={"beam": 5})
    assert store.matching(video_id, "asr_segments", "", "asr.whisper-large-v3@abcdef123456", {"beam": 5}) == info
    assert store.matching(video_id, "asr_segments", "", "asr.whisper-large-v3@000000000000", {"beam": 5}) is None  # model changed
    assert store.matching(video_id, "asr_segments", "", "asr.whisper-large-v3@abcdef123456", {"beam": 1}) is None  # params changed
    storage.physical(info.path).unlink()
    assert store.matching(video_id, "asr_segments", "", "asr.whisper-large-v3@abcdef123456", {"beam": 5}) is None  # file gone


def test_read_returns_the_envelope(store: ArtifactStore, make_video: Callable[..., str]) -> None:
    video_id = make_video()
    info = store.write(video_id=video_id, artifact_type="probe", data=PROBE)
    assert store.read(info)["data"] == PROBE and store.read_data(video_id, "probe") == PROBE
    assert store.read_data(video_id, "ocr") is None


def test_a_database_failure_removes_the_file(store: ArtifactStore, storage: PathResolver, make_video: Callable[..., str],
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    video_id = make_video()

    def boom(*args: object) -> None:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(ArtifactStore, "_register", boom)
    with pytest.raises(sqlite3.OperationalError):
        store.write(video_id=video_id, artifact_type="probe", data=PROBE)
    assert list((storage.data_root / "artifacts" / video_id / "probe").glob("*.json")) == []


def test_artifact_names_are_ascii_even_for_a_tamil_title(store: ArtifactStore, storage: PathResolver,
                                                          make_video: Callable[..., str]) -> None:
    video_id = make_video(title="விரிவுரை 4", original_filename="விரிவுரை 4.mkv")
    info = store.write(video_id=video_id, artifact_type="probe", data=PROBE)
    assert info.path.isascii()
    manifest = json.loads(storage.physical(f"local-storage/artifacts/{video_id}/manifest.json").read_text("utf-8"))
    assert manifest["data"]["video"]["title"] == "விரிவுரை 4"  # Unicode stays in the contents, never in names
    assert art.manifest_key("chapters", "hi") == "chapters:hi" and art.manifest_key("probe", "") == "probe"
