"""The ``wele`` command line, in process (CliRunner) with the heavy parts faked."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from wele import cli, doctor
from wele.contracts import codegen
from wele.doctor import CheckResult
from wele.setup_models import ModelResult, SetupReport

runner = CliRunner()


@pytest.fixture(autouse=True)
def cli_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """An empty .env and a temporary data root, so the developer's real configuration never leaks in."""
    env_file = tmp_path / "empty.env"
    env_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("WELE_ENV_FILE", str(env_file))
    monkeypatch.setenv("WELE_DATA_ROOT", str(tmp_path / "local-storage"))
    return tmp_path


def invoke(*args: str, **kwargs: Any):  # type: ignore[no-untyped-def]
    return runner.invoke(cli.app, list(args), **kwargs)


# Help and wiring ----------------------------------------------------------------------------------------

def test_help_lists_every_command() -> None:
    result = invoke("--help")
    assert result.exit_code == 0
    for command in ("doctor", "migrate", "contracts", "audit", "index", "library", "setup"):
        assert command in result.output


def test_nested_commands_have_help() -> None:
    assert "generate" in invoke("contracts", "--help").output and "check" in invoke("contracts", "--help").output
    assert "models" in invoke("setup", "--help").output
    models = invoke("setup", "models", "--help").output
    for option in ("--dry-run", "--include-optional", "--only"):
        assert option in models


def test_no_arguments_shows_help() -> None:
    assert "Usage" in invoke().output


def test_the_installed_entry_point_matches() -> None:
    from importlib.metadata import entry_points

    scripts = {e.name: e.value for e in entry_points(group="console_scripts") if e.name.startswith("wele")}
    assert scripts == {"wele": "wele.cli:main", "wele-api": "wele.api.main:main", "wele-worker": "wele.worker.main:main"}


# migrate ------------------------------------------------------------------------------------------------

def test_migrate_creates_the_data_folders_and_the_database(cli_environment: Path) -> None:
    first = invoke("migrate")
    assert first.exit_code == 0, first.output
    assert "Folders created: 16" in first.output and "Applied: 0001_initial, 0002_quiz, 0003_retention, 0004_notes" in first.output
    assert "Schema version: 4" in first.output
    assert (cli_environment / "local-storage" / "db" / "wele.sqlite3").is_file()
    second = invoke("migrate")
    assert "Folders created: 0" in second.output and "No pending migrations" in second.output


def test_migrate_applies_the_offline_environment_first() -> None:
    invoke("migrate")
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


# Configuration errors -----------------------------------------------------------------------------------

def test_an_invalid_value_stops_every_command_with_exit_code_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WELE_API_PORT", "0")
    for command in (["migrate"], ["doctor"], ["setup", "models"]):
        result = invoke(*command)
        assert result.exit_code == 2, command
        assert "Invalid WeLe configuration" in result.output and "WELE_API_PORT" in result.output


def test_a_data_root_in_onedrive_is_refused(monkeypatch: pytest.MonkeyPatch, cli_environment: Path) -> None:
    monkeypatch.setenv("WELE_DATA_ROOT", str(cli_environment / "OneDrive" / "local-storage"))
    result = invoke("migrate")
    assert result.exit_code == 2 and "OneDrive" in result.output


# contracts ----------------------------------------------------------------------------------------------

def test_contracts_check_passes_on_the_committed_code() -> None:
    result = invoke("contracts", "check")
    assert result.exit_code == 0 and "up to date" in result.output


def test_contracts_check_fails_and_names_the_difference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codegen, "check", lambda: codegen.CheckReport(["common_schema.py: differs from the schemas"]))
    result = invoke("contracts", "check")
    assert result.exit_code == 1 and "common_schema.py: differs" in result.output


def test_contracts_generate_writes_the_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "_generated"
    monkeypatch.setattr(codegen, "GENERATED_DIR", target)
    result = invoke("contracts", "generate")
    assert result.exit_code == 0
    assert "wrote api_schema.py" in result.output and "wrote common_schema.py" in result.output
    assert (target / "api_schema.py").is_file()
    assert codegen.check(target).ok


# audit --------------------------------------------------------------------------------------------------

def test_audit_without_qdrant_says_so_and_does_not_pretend_to_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WELE_QDRANT_URL", "http://127.0.0.1:1")
    result = invoke("audit")
    assert result.exit_code == 2
    assert "Qdrant is not reachable" in result.output and "PASSED" not in result.output


# doctor -------------------------------------------------------------------------------------------------

def fake_doctor(monkeypatch: pytest.MonkeyPatch, system: list[CheckResult], models: list[CheckResult]) -> None:
    monkeypatch.setattr(doctor, "run_checks", lambda settings: system)
    monkeypatch.setattr(doctor, "run_model_checks", lambda settings, results=None: models)


def test_doctor_prints_both_sections_and_exits_zero_when_nothing_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_doctor(monkeypatch, [CheckResult("Python", "ok", "3.12.10"), CheckResult("PyTorch", "warn", "not installed yet")],
                [CheckResult("Model vad.silero", "warn", "not installed yet")])
    result = invoke("doctor")
    assert result.exit_code == 0
    assert "System" in result.output and "Models" in result.output and "[ OK ] Python" in result.output
    assert "1 ok, 2 warning(s), 0 failed" in result.output


def test_doctor_exits_one_when_anything_fails_and_still_prints_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_doctor(monkeypatch, [CheckResult("FFmpeg", "fail", "ffmpeg not found", "winget install Gyan.FFmpeg")], [])
    result = invoke("doctor")
    assert result.exit_code == 1 and "[FAIL] FFmpeg" in result.output and "fix: winget install Gyan.FFmpeg" in result.output


def test_a_failing_model_row_also_fails_the_doctor(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_doctor(monkeypatch, [CheckResult("Python", "ok", "3.12")],
                [CheckResult("Model embed.bge-m3", "fail", "not downloaded yet", "wele setup models")])
    assert invoke("doctor").exit_code == 1


def test_doctor_json(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_doctor(monkeypatch, [CheckResult("Python", "ok", "3.12.10")], [CheckResult("Model a", "fail", "x", "y")])
    result = invoke("doctor", "--json")
    payload = json.loads(result.output)
    assert payload == {"checks": [{"check": "Python", "status": "ok", "detail": "3.12.10", "fix": None}],
                       "models": [{"check": "Model a", "status": "fail", "detail": "x", "fix": "y"}]}
    assert result.exit_code == 1


# setup models -------------------------------------------------------------------------------------------

def capture_setup(monkeypatch: pytest.MonkeyPatch, report: SetupReport) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_run_setup(settings: Any, **kwargs: Any) -> SetupReport:
        seen.update(kwargs)
        return report

    monkeypatch.setattr("wele.setup_models.run_setup", fake_run_setup)
    return seen


def ok_report() -> SetupReport:
    return SetupReport(results=[
        ModelResult("embed.bge-m3", "BAAI/bge-m3", "downloaded", "a" * 40, 2_300_000_000, 2_300_000_000, "downloaded 2.3 GB"),
        ModelResult("asr.whisper-large-v3", "Systran/faster-whisper-large-v3", "present", "b" * 40, 3_100_000_000, 0, "already in the local cache"),
        ModelResult("ocr.surya", "Surya", "skipped", None, None, None, "download hook not registered yet (the visual analysis module adds it)"),
    ])


def test_setup_models_passes_the_options_and_the_token_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_cli_secret_value")
    seen = capture_setup(monkeypatch, ok_report())
    result = invoke("setup", "models", "--include-optional", "--only", "embed.bge-m3", "--only", "rerank.bge-reranker-v2-m3")
    assert result.exit_code == 0
    assert seen["token"] == "hf_cli_secret_value"
    assert seen["include_optional"] is True and seen["dry_run"] is False
    assert seen["only"] == ["embed.bge-m3", "rerank.bge-reranker-v2-m3"]
    assert "hf_cli_secret_value" not in result.output, "the token is never printed"


def test_setup_models_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = capture_setup(monkeypatch, ok_report())
    assert invoke("setup", "models").exit_code == 0
    assert (seen["token"], seen["include_optional"], seen["only"], seen["dry_run"]) == (None, False, None, False)


def test_setup_models_dry_run_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = capture_setup(monkeypatch, ok_report())
    invoke("setup", "models", "--dry-run")
    assert seen["dry_run"] is True


def test_setup_models_prints_each_model_with_its_status_size_and_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    capture_setup(monkeypatch, ok_report())
    lines = invoke("setup", "models").output.splitlines()
    bge = next(line for line in lines if "embed.bge-m3" in line)
    assert bge.startswith("[ OK ]") and "downloaded" in bge and "2.3 GB" in bge and "rev aaaaaaaaaaaa" in bge
    assert next(line for line in lines if "asr.whisper" in line).startswith("[ OK ]")
    assert next(line for line in lines if "ocr.surya" in line).startswith("[SKIP]")


def test_setup_models_exits_one_and_prints_the_fix_when_a_model_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    report = SetupReport(results=[ModelResult("vlm.qwen3.5-9b", "qwen3.5:9b", "failed", message="Ollama is not reachable",
                                              fix="Start the Ollama tray app")])
    capture_setup(monkeypatch, report)
    result = invoke("setup", "models")
    assert result.exit_code == 1 and "[FAIL] vlm.qwen3.5-9b" in result.output and "fix: Start the Ollama tray app" in result.output


def test_setup_models_prints_preflight_problems_and_exits_one(monkeypatch: pytest.MonkeyPatch) -> None:
    report = SetupReport(
        results=[ModelResult("embed.bge-m3", "BAAI/bge-m3", "skipped", message="not downloaded: fix the problems above first")],
        preflight_problems=[("asr.indicconformer-600m: gated", "Accept the terms and set HF_TOKEN")])
    capture_setup(monkeypatch, report)
    result = invoke("setup", "models")
    assert result.exit_code == 1
    assert "PROBLEM: asr.indicconformer-600m: gated" in result.output and "fix: Accept the terms and set HF_TOKEN" in result.output


def test_setup_models_shows_download_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    from wele.setup_models import ProgressEvent

    def fake_run_setup(settings: Any, **kwargs: Any) -> SetupReport:
        kwargs["progress"](ProgressEvent("embed.bge-m3", "downloading", 1_000_000_000, 2_300_000_000, "BAAI/bge-m3"))
        kwargs["progress"](ProgressEvent("embed.bge-m3", "downloading", 2_000_000_000, 2_300_000_000, "BAAI/bge-m3"))  # too soon
        kwargs["progress"](ProgressEvent("embed.bge-m3", "checking"))
        return ok_report()

    monkeypatch.setattr("wele.setup_models.run_setup", fake_run_setup)
    output = invoke("setup", "models").output
    assert "embed.bge-m3: 1.0 GB / 2.3 GB" in output
    assert "2.0 GB / 2.3 GB" not in output, "progress lines are throttled"


def test_setup_models_with_the_real_planner_and_a_fake_machine(monkeypatch: pytest.MonkeyPatch, cli_environment: Path) -> None:
    """End to end through the CLI: Ollama is not running and nothing is cached, offline. Fails clearly, exits 1."""
    monkeypatch.setenv("WELE_OLLAMA_URL", "http://127.0.0.1:1")
    monkeypatch.setattr("wele.setup_models.HuggingFaceHub.cached_revision", lambda self, repo, patterns=(): None)

    def no_internet(self: Any, repo: str, patterns: tuple[str, ...], token: str | None) -> Any:
        from wele.setup_models import FIX_INTERNET, SetupError

        raise SetupError(f"Listing {repo} failed: getaddrinfo failed", FIX_INTERNET)

    monkeypatch.setattr("wele.setup_models.HuggingFaceHub.plan", no_internet)

    def no_access_check(self: Any, repo: str, token: str | None) -> None:
        from wele.setup_models import FIX_INTERNET, SetupError

        raise SetupError(f"Could not reach Hugging Face for {repo}", FIX_INTERNET)

    monkeypatch.setattr("wele.setup_models.HuggingFaceHub.check_access", no_access_check)
    result = invoke("setup", "models", "--dry-run")
    assert result.exit_code == 1
    assert "[FAIL] vlm.qwen3.5-9b" in result.output and "Start the Ollama tray app" in result.output
    assert "[FAIL] embed.bge-m3" in result.output and "internet connection" in result.output
    assert "[ OK ] vad.silero" in result.output and "nothing to download" in result.output  # bundled
