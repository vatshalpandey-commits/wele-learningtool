from __future__ import annotations

from pathlib import Path

import pytest

from wele.config import (
    ConfigError,
    Settings,
    all_env_names,
    env_name,
    find_repo_root,
    is_inside_onedrive,
    load_settings,
)
from wele.registry import REGISTRY, effective_model_id

REPO_ROOT = find_repo_root()


def test_defaults_are_the_documented_values(tmp_path: Path) -> None:
    s = load_settings(env_file=None, data_root=tmp_path)
    assert s.api_port == 8000
    assert s.qdrant_url == "http://127.0.0.1:6333"
    assert s.ollama_url == "http://127.0.0.1:11434"
    assert s.dev_allow_missing_stages is False
    assert s.test_media_dir is None
    # WF-02 gating, WF-03 language ID, WF-01 chunking, WF-04 QA
    assert (s.frame_interval_s, s.gate_phash_max_distance, s.gate_ssim_duplicate) == (2.0, 6, 0.92)
    assert (s.gate_ssim_build_min, s.gate_stability_ssim, s.gate_max_frames_per_hour) == (0.80, 0.90, 240)
    assert (s.lid_confident_min, s.lid_mixed_min, s.lid_smoothing_weights) == (0.6, 0.3, (0.25, 0.5, 0.25))
    assert (s.chunk_target_s, s.chunk_min_s, s.chunk_max_s, s.chunk_max_chars) == (30.0, 8.0, 60.0, 1200)
    assert (s.qa_evidence_token_budget, s.qa_point_window_s, s.qa_num_ctx) == (6000, 15.0, 16384)
    assert (s.job_lease_ttl_s, s.job_heartbeat_s, s.gpu_lease_ttl_s) == (60, 10, 30)
    assert s.retry_backoff_s == (30, 120, 600)


def test_default_data_root_is_local_storage_in_the_repo() -> None:
    assert load_settings(env_file=None).data_root == REPO_ROOT / "local-storage"


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("WELE_API_PORT", "8123")
    monkeypatch.setenv("WELE_GATE_SSIM_DUPLICATE", "0.95")
    monkeypatch.setenv("WELE_DEV_ALLOW_MISSING_STAGES", "1")
    monkeypatch.setenv("WELE_LID_SMOOTHING_WEIGHTS", "0.2, 0.6, 0.2")
    monkeypatch.setenv("WELE_RETRY_BACKOFF_S", "5,10,20")
    monkeypatch.setenv("WELE_TEST_MEDIA_DIR", str(tmp_path))
    s = load_settings(env_file=None)
    assert s.api_port == 8123
    assert s.gate_ssim_duplicate == 0.95
    assert s.dev_allow_missing_stages is True
    assert s.lid_smoothing_weights == (0.2, 0.6, 0.2)
    assert s.retry_backoff_s == (5, 10, 20)
    assert s.test_media_dir == tmp_path


def test_empty_value_means_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WELE_TEST_MEDIA_DIR", "")
    monkeypatch.setenv("WELE_FFMPEG_PATH", "")
    s = load_settings(env_file=None)
    assert s.test_media_dir is None and s.ffmpeg_path is None


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("WELE_API_PORT", "99999", "65535"),
        ("WELE_API_PORT", "eight", "integer"),
        ("WELE_QDRANT_URL", "localhost:6333", "http(s) URL"),
        ("WELE_OLLAMA_URL", "ftp://127.0.0.1", "http(s) URL"),
        ("WELE_GATE_SSIM_DUPLICATE", "1.5", "less than or equal to 1"),
        ("WELE_FRAME_INTERVAL_S", "0", "greater than 0"),
        ("WELE_DEV_ALLOW_MISSING_STAGES", "maybe", "bool"),
        ("WELE_MODEL_EMBED_BGE_M3", "   ", "cannot be blank"),
        ("WELE_LID_SMOOTHING_WEIGHTS", "0.5,0.5,0.5", "sum to 1"),
        ("WELE_CHUNK_TARGET_S", "5", "chunk_min_s <= chunk_target_s <= chunk_max_s"),
        ("WELE_JOB_HEARTBEAT_S", "45", "half of job_lease_ttl_s"),
    ],
)
def test_invalid_value_fails_fast_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch, key: str, value: str, reason: str
) -> None:
    monkeypatch.setenv(key, value)
    with pytest.raises(ConfigError) as caught:
        load_settings(env_file=None)
    message = str(caught.value)
    assert reason in message
    if not key.startswith(("WELE_CHUNK", "WELE_JOB", "WELE_LID_SMOOTHING")):
        assert key in message  # the message names the bad key, not just the reason
    assert "Invalid WeLe configuration" in message


def test_all_problems_are_reported_together(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WELE_API_PORT", "0")
    monkeypatch.setenv("WELE_QDRANT_URL", "nope")
    with pytest.raises(ConfigError) as caught:
        load_settings(env_file=None)
    assert len(caught.value.problems) == 2


@pytest.mark.parametrize(
    "path",
    [
        r"C:\Users\vatsh\OneDrive\WeLe\local-storage",
        r"C:\Users\vatsh\OneDrive - Personal\data\local-storage",
        r"D:\onedrive\x",
        "/home/me/OneDrive-Contoso/local-storage",
    ],
)
def test_onedrive_data_root_is_refused(path: str) -> None:
    assert is_inside_onedrive(path)
    with pytest.raises(ConfigError, match="OneDrive"):
        load_settings(env_file=None, data_root=path)


def test_onedrive_folder_from_the_environment_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    synced = tmp_path / "Cloud Sync"
    monkeypatch.setenv("OneDrive", str(synced))
    assert is_inside_onedrive(synced / "WeLe")
    assert not is_inside_onedrive(tmp_path / "elsewhere")
    with pytest.raises(ConfigError, match="OneDrive"):
        load_settings(env_file=None, data_root=synced / "WeLe")


def test_a_normal_folder_is_not_onedrive(tmp_path: Path) -> None:
    assert not is_inside_onedrive(r"C:\dev\WeLe\local-storage")
    assert not is_inside_onedrive(tmp_path / "local-storage")
    assert not is_inside_onedrive(r"C:\dev\OneDriveBackups\x")  # only OneDrive / "OneDrive - name" count


def test_data_root_that_is_a_file_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "not-a-folder"
    target.write_text("x")
    with pytest.raises(ConfigError, match="not a folder"):
        load_settings(env_file=None, data_root=target)


def test_relative_data_root_is_relative_to_the_repo() -> None:
    assert load_settings(env_file=None, data_root="some-data").data_root == REPO_ROOT / "some-data"


def test_env_file_is_read_and_environment_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("WELE_API_PORT=8100\nWELE_QA_NUM_CTX=8192\nHF_TOKEN=not-ours\n", encoding="utf-8")
    assert load_settings(env_file=env_file).api_port == 8100
    monkeypatch.setenv("WELE_API_PORT", "8200")
    s = load_settings(env_file=env_file)
    assert (s.api_port, s.qa_num_ctx) == (8200, 8192)


def test_unknown_wele_key_in_env_file_is_an_error(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("WELE_API_PROT=9000\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="WELE_API_PROT"):
        load_settings(env_file=env_file)


def test_env_file_variable_must_point_to_a_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("WELE_ENV_FILE", str(tmp_path / "missing.env"))
    with pytest.raises(ConfigError, match="WELE_ENV_FILE"):
        load_settings()


def test_env_example_lists_every_key_with_its_default() -> None:
    from dotenv import dotenv_values

    example = REPO_ROOT / ".env.example"
    listed = dotenv_values(example)
    assert sorted(listed) == sorted(all_env_names()), "keep .env.example and Settings in step"

    from_example = load_settings(env_file=example, data_root=REPO_ROOT / "local-storage")
    defaults = load_settings(env_file=None, data_root=REPO_ROOT / "local-storage")
    differing = {
        name for name in Settings.model_fields if getattr(from_example, name) != getattr(defaults, name)
    }
    assert differing == set(), f".env.example shows non-default values for {sorted(differing)}"


def test_every_registry_entry_has_its_own_model_key() -> None:
    names = set(all_env_names())
    for spec in REGISTRY:
        assert spec.env_name in names
        assert effective_model_id(spec) == spec.model_id
    assert len({spec.env_name for spec in REGISTRY}) == len(REGISTRY) == 15


def test_model_override_changes_the_effective_model_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WELE_MODEL_EMBED_BGE_M3", "BAAI/bge-m3-custom")
    s = load_settings(env_file=None)
    spec = next(spec for spec in REGISTRY if spec.model_key == "embed.bge-m3")
    assert effective_model_id(spec, s) == "BAAI/bge-m3-custom"
    assert env_name("model_embed_bge_m3") == spec.env_name
