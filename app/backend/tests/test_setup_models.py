"""``wele setup models`` with fake adapters: no network, no downloads, no real cache."""

from __future__ import annotations

import hashlib
import http.server
import json
import logging
import os
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

import pytest

from wele import registry
from wele.config import Settings
from wele.offline_guard import OfflineGuard
from wele.registry import REGISTRY, UNRESOLVED_REVISION
from wele.setup_models import (
    FIX_DISK,
    FIX_INTERNET,
    FIX_OLLAMA,
    AccessDenied,
    DownloadContext,
    DownloadOutcome,
    OllamaClient,
    ProgressEvent,
    RepoPlan,
    SetupError,
    format_bytes,
    gated_fix,
    guard_bypassed,
    run_setup,
)
from wele.storage.db import connect
from wele.storage.paths import PathResolver

GATED = "ai4bharat/indic-conformer-600m-multilingual"
WHISPER = "Systran/faster-whisper-large-v3"
TOKEN = "hf_valid_token_0123456789"


def commit_of(repo_id: str) -> str:
    return hashlib.sha1(repo_id.encode()).hexdigest()  # 40 hex characters, like a Hugging Face commit


class FakeHub:
    """Stands in for huggingface_hub: remembers what is cached and what was asked of it."""

    def __init__(self, cache: Path, *, size: int = 1_000_000) -> None:
        self._cache = cache
        self.size = size
        self.sizes: dict[str, int] = {}
        self.cached: dict[str, str] = {}
        self.calls: list[tuple[str, str]] = []
        self.fail_download: set[str] = set()
        self.offline_flag_seen: list[str | None] = []
        self.hub_constant_seen: list[bool] = []
        self.no_network = False

    def cache_dir(self) -> Path:
        return self._cache

    def cached_revision(self, repo_id: str, ignore_patterns: tuple[str, ...] = ()) -> str | None:
        self.calls.append(("cached_revision", repo_id))
        return self.cached.get(repo_id)

    def check_access(self, repo_id: str, token: str | None) -> None:
        self.calls.append(("check_access", repo_id))
        if repo_id == GATED and token != TOKEN:
            raise AccessDenied(f"{repo_id} is gated and this token has no access to it", gated_fix(repo_id))

    def plan(self, repo_id: str, ignore_patterns: tuple[str, ...], token: str | None) -> RepoPlan:
        self.calls.append(("plan", repo_id))
        assert not self.no_network, "this run must not need the internet"
        import huggingface_hub.constants as constants

        self.offline_flag_seen.append(os.environ.get("HF_HUB_OFFLINE"))
        self.hub_constant_seen.append(constants.HF_HUB_OFFLINE)
        size = self.sizes.get(repo_id, self.size)
        return RepoPlan(commit_of(repo_id), size, 0 if repo_id in self.cached else size)

    def download(self, repo_id: str, ignore_patterns: tuple[str, ...], token: str | None, on_bytes: Callable[[int], None]) -> str:
        self.calls.append(("download", repo_id))
        if repo_id in self.fail_download:
            raise SetupError(f"Downloading {repo_id} failed: 401 for token {token}", FIX_INTERNET)
        on_bytes(500_000)
        on_bytes(500_000)
        self.cached[repo_id] = commit_of(repo_id)
        return commit_of(repo_id)

    def called(self, what: str) -> list[str]:
        return [repo for kind, repo in self.calls if kind == what]


class FakeOllama:
    def __init__(self, tags: dict[str, str] | None = None, *, running: bool = True) -> None:
        self._tags = dict(tags or {})
        self.running = running
        self.pulled: list[str] = []

    def tags(self) -> dict[str, str]:
        if not self.running:
            raise SetupError("Ollama is not reachable at http://127.0.0.1:11434", FIX_OLLAMA)
        return dict(self._tags)

    def pull(self, name: str, on_progress: Callable[[int | None, int | None, str], None]) -> None:
        if not self.running:
            raise SetupError("Ollama stopped answering", FIX_OLLAMA)
        self.pulled.append(name)
        on_progress(1_000, 2_000, "pulling manifest")
        on_progress(2_000, 2_000, "success")
        self._tags[name] = hashlib.sha256(name.encode()).hexdigest()


@pytest.fixture
def hub(tmp_path: Path) -> FakeHub:
    return FakeHub(tmp_path / "hf-cache")


@pytest.fixture
def ollama() -> FakeOllama:
    return FakeOllama()


@pytest.fixture(autouse=True)
def clean_hooks(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # The real Surya hook would go online; it has its own tests in test_surya_hook.py.
    monkeypatch.setattr(registry, "HOOK_MODULES", ("wele.asr.setup_hook",))
    registry.clear_download_hooks()
    yield
    registry.clear_download_hooks()


def models_table(storage: PathResolver) -> dict[str, sqlite3.Row]:
    with closing(connect(storage.db_path)) as conn:
        return {r["model_key"]: r for r in conn.execute("SELECT * FROM models ORDER BY rowid")}


def revisions(storage: PathResolver) -> dict[str, str]:
    return {key: row["revision"] for key, row in models_table(storage).items()}


def statuses(report) -> dict[str, str]:  # type: ignore[no-untyped-def]
    return {r.model_key: r.status for r in report.results}


HF_KEYS = ["lid.whisper-large-v3", "asr.whisper-voice", "asr.indicconformer-600m", "mt.indictrans2-indic-en", "mt.indictrans2-en-indic",
           "mt.indictrans2-indic-indic", "embed.bge-m3", "rerank.bge-reranker-v2-m3"]


# The first run ------------------------------------------------------------------------------------------

def test_the_first_run_downloads_every_registered_model_that_can_be_downloaded(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama
) -> None:
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    assert report.ok and not report.preflight_problems and not report.dry_run
    assert [r.model_key for r in report.results] == [spec.model_key for spec in REGISTRY]  # registry order, all 15

    found = statuses(report)
    for key in [*HF_KEYS, "vlm.qwen3.5-9b"]:
        assert found[key] == "downloaded", key
    assert found["asr.whisper-large-v3"] == "present"  # same repository as lid.whisper-large-v3
    assert {k for k, v in found.items() if v == "skipped"} == {
        "ocr.surya", "ocr.tesseract", "vlm.qwen3.6-35b-a3b", "query_lid.indiclid"}

    assert sorted(hub.called("download")) == sorted([WHISPER, "Systran/faster-whisper-small", GATED, "ai4bharat/indictrans2-indic-en-1B",
        "ai4bharat/indictrans2-en-indic-1B", "ai4bharat/indictrans2-indic-indic-1B", "BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"])
    assert hub.called("download").count(WHISPER) == 1, "two keys, one download"
    assert ollama.pulled == ["qwen3.5:9b"]


def test_each_resolved_revision_is_recorded_in_the_models_table(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama
) -> None:
    run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    found = revisions(storage)
    assert found["embed.bge-m3"] == commit_of("BAAI/bge-m3")
    assert found["asr.indicconformer-600m"] == commit_of(GATED)
    assert found["lid.whisper-large-v3"] == found["asr.whisper-large-v3"] == commit_of(WHISPER)
    digest = hashlib.sha256(b"qwen3.5:9b").hexdigest()
    assert found["vlm.qwen3.5-9b"] == digest and ":" not in found["vlm.qwen3.5-9b"]  # an Ollama digest, no "sha256:"
    for key in ("ocr.surya", "ocr.tesseract", "vlm.qwen3.6-35b-a3b", "query_lid.indiclid"):
        assert found[key] == UNRESOLVED_REVISION
    assert found["vad.silero"].startswith("silero")  # bundled: the package version
    # a recorded revision makes a valid model ref (<model_key>@<first 12 characters>)
    assert registry.model_ref("embed.bge-m3", found["embed.bge-m3"]) == f"embed.bge-m3@{commit_of('BAAI/bge-m3')[:12]}"


def test_sizes_are_reported(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    hub.sizes["BAAI/bge-m3"] = 2_300_000_000
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    result = next(r for r in report.results if r.model_key == "embed.bge-m3")
    assert result.size_bytes == 2_300_000_000 == result.download_bytes
    assert "2.3 GB" in result.message


# Running it again ---------------------------------------------------------------------------------------

def test_running_it_again_changes_nothing_and_needs_no_network(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama
) -> None:
    run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    before = {k: tuple(v) for k, v in models_table(storage).items()}
    hub.calls.clear()
    hub.no_network = True  # plan() would fail: an offline re-run must be decided from the cache alone
    ollama.pulled.clear()

    report = run_setup(settings, token=None, hub=hub, ollama=ollama)  # not even the token is needed now

    assert report.ok
    assert hub.called("download") == [] and hub.called("plan") == [] and hub.called("check_access") == []
    assert ollama.pulled == []
    found = statuses(report)
    assert [k for k, v in found.items() if v == "present"] and "downloaded" not in found.values()
    assert {k for k, v in found.items() if v == "skipped"} == {
        "ocr.surya", "ocr.tesseract", "vlm.qwen3.6-35b-a3b", "query_lid.indiclid"}
    after = {k: tuple(v) for k, v in models_table(storage).items()}
    assert after == before, "not even registered_at moved"


def test_a_model_that_is_cached_but_not_recorded_gets_its_revision_recorded(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama
) -> None:
    hub.cached["BAAI/bge-m3"] = commit_of("BAAI/bge-m3")  # downloaded by hand earlier
    report = run_setup(settings, token=TOKEN, only=["embed.bge-m3"], hub=hub, ollama=ollama)
    assert statuses(report) == {"embed.bge-m3": "present"}
    assert hub.called("download") == []
    assert revisions(storage)["embed.bge-m3"] == commit_of("BAAI/bge-m3")


def test_a_new_data_root_records_cached_models_without_the_network(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama
) -> None:
    """A second data root on a PC that already has the models (first-run wizard, a restore into a new folder)."""
    for repo in ("BAAI/bge-m3", GATED):
        hub.cached[repo] = commit_of(repo)
    hub.no_network = True  # plan() would fail
    report = run_setup(settings, token=None, only=["embed.bge-m3", "asr.indicconformer-600m"], hub=hub, ollama=ollama)
    assert report.ok and set(statuses(report).values()) == {"present"}
    assert hub.called("plan") == [] and hub.called("check_access") == [] and hub.called("download") == []
    assert revisions(storage)["embed.bge-m3"] == commit_of("BAAI/bge-m3")
    assert revisions(storage)["asr.indicconformer-600m"] == commit_of(GATED)


def test_an_interrupted_run_resumes_with_only_what_is_missing(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama
) -> None:
    hub.fail_download = {"BAAI/bge-m3"}
    first = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    assert statuses(first)["embed.bge-m3"] == "failed" and not first.ok
    assert revisions(storage)["embed.bge-m3"] == UNRESOLVED_REVISION  # a failed download records nothing
    assert statuses(first)["mt.indictrans2-indic-en"] == "downloaded", "one failure does not stop the others"

    hub.fail_download.clear()
    hub.calls.clear()
    second = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    assert second.ok
    assert hub.called("download") == ["BAAI/bge-m3"]
    assert revisions(storage)["embed.bge-m3"] == commit_of("BAAI/bge-m3")


# Gated access and disk space ----------------------------------------------------------------------------

@pytest.mark.parametrize("token", [None, "hf_wrong_token"])
def test_gated_access_is_checked_before_anything_is_downloaded(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama, token: str | None
) -> None:
    report = run_setup(settings, token=token, hub=hub, ollama=ollama)
    assert not report.ok
    (problem, fix), = report.preflight_problems
    assert "asr.indicconformer-600m" in problem and "gated" in problem
    assert fix is not None
    assert f"https://huggingface.co/{GATED}" in fix and "HF_TOKEN" in fix and "accept the model terms" in fix
    assert hub.called("download") == [] and ollama.pulled == [], "nothing is downloaded when the check fails"
    found = statuses(report)
    assert found["asr.indicconformer-600m"] == "failed"
    assert found["embed.bge-m3"] == "skipped"
    assert "fix the problems above first" in next(r for r in report.results if r.model_key == "embed.bge-m3").message
    assert set(revisions(storage).values()) == {UNRESOLVED_REVISION}


def test_not_enough_disk_space_stops_the_run_with_a_fix(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub.sizes["BAAI/bge-m3"] = 2_300_000_000
    monkeypatch.setattr("wele.setup_models._free_bytes", lambda path: 1_000_000_000)
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    assert not report.ok
    (problem, fix), = report.preflight_problems
    assert "not enough free disk space" in problem and "1.0 GB are free" in problem
    assert fix == FIX_DISK and "HF_HOME" in fix
    assert hub.called("download") == [] and ollama.pulled == []


def test_enough_disk_space_passes(settings: Settings, hub: FakeHub, ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch) -> None:
    hub.sizes["BAAI/bge-m3"] = 2_300_000_000
    monkeypatch.setattr("wele.setup_models._free_bytes", lambda path: 400_000_000_000)
    assert run_setup(settings, token=TOKEN, hub=hub, ollama=ollama).ok


def test_the_disk_check_adds_up_everything_that_lands_on_one_drive(
    settings: Settings, hub: FakeHub, ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub.size = 3_000_000_000  # 7 repositories, about 21 GB, and qwen3.5:9b on top
    monkeypatch.setattr("wele.setup_models._free_bytes", lambda path: 22_000_000_000)
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    assert any("not enough free disk space" in p for p, _ in report.preflight_problems)


# Dry run ------------------------------------------------------------------------------------------------

def test_a_dry_run_plans_and_changes_nothing(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama
) -> None:
    hub.sizes["BAAI/bge-m3"] = 2_300_000_000
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama, dry_run=True)
    assert report.dry_run and report.ok
    assert hub.called("download") == [] and ollama.pulled == []
    assert set(revisions(storage).values()) == {UNRESOLVED_REVISION}
    found = statuses(report)
    assert {k for k, v in found.items() if v == "would_download"} >= {*HF_KEYS, "vlm.qwen3.5-9b"}
    assert next(r for r in report.results if r.model_key == "embed.bge-m3").download_bytes == 2_300_000_000


def test_a_dry_run_still_reports_a_gated_problem(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    report = run_setup(settings, token=None, hub=hub, ollama=ollama, dry_run=True)
    assert report.preflight_problems and not report.ok


# Ollama and the optional model --------------------------------------------------------------------------

def test_the_optional_model_is_skipped_unless_asked_for(
    settings: Settings, hub: FakeHub, ollama: FakeOllama
) -> None:
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    optional = next(r for r in report.results if r.model_key == "vlm.qwen3.6-35b-a3b")
    assert optional.status == "skipped" and "--include-optional" in optional.message
    assert ollama.pulled == ["qwen3.5:9b"]

    again = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama, include_optional=True)
    assert statuses(again)["vlm.qwen3.6-35b-a3b"] == "downloaded"
    assert ollama.pulled == ["qwen3.5:9b", "qwen3.6:35b-a3b-coding"]


def test_an_optional_model_that_is_already_installed_is_recorded_without_asking(
    settings: Settings, storage: PathResolver, hub: FakeHub
) -> None:
    ollama = FakeOllama({"qwen3.6:35b-a3b-coding": "c" * 64})  # already on this PC
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    assert statuses(report)["vlm.qwen3.6-35b-a3b"] == "present"
    assert revisions(storage)["vlm.qwen3.6-35b-a3b"] == "c" * 64


def test_an_explicit_request_includes_the_optional_model(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    report = run_setup(settings, token=TOKEN, only=["vlm.qwen3.6-35b-a3b"], hub=hub, ollama=ollama)
    assert statuses(report) == {"vlm.qwen3.6-35b-a3b": "downloaded"}


def test_ollama_not_running_fails_only_its_own_models(
    settings: Settings, storage: PathResolver, hub: FakeHub
) -> None:
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=FakeOllama(running=False))
    found = statuses(report)
    assert found["vlm.qwen3.5-9b"] == "failed"
    failed = next(r for r in report.results if r.model_key == "vlm.qwen3.5-9b")
    assert failed.fix == FIX_OLLAMA and "not reachable" in failed.message
    assert found["vlm.qwen3.6-35b-a3b"] == "skipped"  # optional: not worth a failure
    assert found["embed.bge-m3"] == "downloaded", "the Hugging Face models still go ahead"
    assert not report.ok and not report.preflight_problems


# Selecting models ---------------------------------------------------------------------------------------

def test_only_limits_the_run(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    report = run_setup(settings, token=TOKEN, only=["embed.bge-m3", "rerank.bge-reranker-v2-m3"], hub=hub, ollama=ollama)
    assert statuses(report) == {"embed.bge-m3": "downloaded", "rerank.bge-reranker-v2-m3": "downloaded"}
    assert ollama.pulled == []


def test_an_unknown_model_key_is_an_error_that_lists_the_known_ones(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    with pytest.raises(KeyError, match="embed.bge-m3"):
        run_setup(settings, only=["embed.nope"], hub=hub, ollama=ollama)


def test_a_model_id_from_the_configuration_is_used_and_recorded(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama
) -> None:
    swapped = settings.model_copy(update={"model_embed_bge_m3": "BAAI/bge-m3-custom"})
    run_setup(swapped, token=TOKEN, only=["embed.bge-m3"], hub=hub, ollama=ollama)
    assert hub.called("download") == ["BAAI/bge-m3-custom"]
    row = models_table(storage)["embed.bge-m3"]
    assert (row["model_id"], row["revision"]) == ("BAAI/bge-m3-custom", commit_of("BAAI/bge-m3-custom"))


# Download hooks -------------------------------------------------------------------------

def test_a_registered_hook_downloads_its_model_and_is_recorded(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama
) -> None:
    seen: list[DownloadContext] = []

    def surya_hook(ctx: DownloadContext) -> DownloadOutcome:
        seen.append(ctx)
        ctx.progress(ProgressEvent(ctx.spec.model_key, "downloading", 5, 10, "surya files"))
        return DownloadOutcome("downloaded", revision="f" * 64, size_bytes=5, message="fetched Surya's files")

    registry.register_download_hook("ocr.surya", surya_hook)
    events: list[ProgressEvent] = []
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama, progress=events.append)

    (ctx,) = seen
    assert (ctx.spec.model_key, ctx.model_id, ctx.token) == ("ocr.surya", "Surya", TOKEN)
    assert ctx.settings is settings
    result = next(r for r in report.results if r.model_key == "ocr.surya")
    assert (result.status, result.revision, result.message) == ("downloaded", "f" * 64, "fetched Surya's files")
    assert revisions(storage)["ocr.surya"] == "f" * 64
    assert any(e.model_key == "ocr.surya" and e.phase == "downloading" for e in events)


def test_a_hook_runs_on_every_run_and_not_in_a_dry_run(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    calls: list[int] = []

    def hook(ctx: DownloadContext) -> DownloadOutcome:
        calls.append(1)
        return DownloadOutcome("present", revision="a" * 64, message="already there")

    registry.register_download_hook("query_lid.indiclid", hook)
    run_setup(settings, token=TOKEN, only=["query_lid.indiclid"], hub=hub, ollama=ollama, dry_run=True)
    assert calls == []
    run_setup(settings, token=TOKEN, only=["query_lid.indiclid"], hub=hub, ollama=ollama)
    run_setup(settings, token=TOKEN, only=["query_lid.indiclid"], hub=hub, ollama=ollama)
    assert calls == [1, 1]


def test_a_failing_hook_does_not_take_the_run_down(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    def hook(ctx: DownloadContext) -> DownloadOutcome:
        raise SetupError("Surya's server said no", "Try again later.")

    registry.register_download_hook("ocr.surya", hook)
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    surya = next(r for r in report.results if r.model_key == "ocr.surya")
    assert (surya.status, surya.fix) == ("failed", "Try again later.")
    assert statuses(report)["embed.bge-m3"] == "downloaded"


def test_models_without_a_hook_say_which_prompt_adds_it(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    messages = {r.model_key: r.message for r in report.results if r.status == "skipped"}
    assert "vad.silero" not in messages  # bundled, present
    assert next(r for r in report.results if r.model_key == "vad.silero").status == "present"
    assert "visual analysis" in messages["ocr.surya"] and "hook not registered" in messages["ocr.surya"]
    assert "multilingual" in messages["query_lid.indiclid"]
    assert "wele doctor" in messages["ocr.tesseract"]


def test_a_hook_for_an_unknown_model_is_refused() -> None:
    with pytest.raises(KeyError, match="Unknown model key"):
        registry.register_download_hook("nope.nope", lambda ctx: None)


# The offline guard --------------------------------------------------------------------------------------

def test_the_offline_guard_is_lifted_for_the_run_only_and_restored(
    settings: Settings, hub: FakeHub, ollama: FakeOllama
) -> None:
    import huggingface_hub.constants as constants

    OfflineGuard(enabled=True).apply_environment()
    assert os.environ["HF_HUB_OFFLINE"] == "1" and constants.HF_HUB_OFFLINE is True
    run_setup(settings, token=TOKEN, only=["embed.bge-m3"], hub=hub, ollama=ollama)
    assert hub.offline_flag_seen == [None], "huggingface_hub could go online during the run"
    assert hub.hub_constant_seen == [False]
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1", "and is back offline afterwards"
    assert constants.HF_HUB_OFFLINE is True


def test_the_flags_stay_unset_if_they_were_unset(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    run_setup(settings, token=TOKEN, only=["embed.bge-m3"], hub=hub, ollama=ollama)
    assert "HF_HUB_OFFLINE" not in os.environ and "TRANSFORMERS_OFFLINE" not in os.environ


def test_the_flags_are_restored_even_when_the_run_blows_up(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    OfflineGuard(enabled=True).apply_environment()
    with pytest.raises(RuntimeError), guard_bypassed():
        assert "HF_HUB_OFFLINE" not in os.environ
        raise RuntimeError("boom")
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_the_setting_that_turns_the_guard_on_is_not_touched(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama
) -> None:
    run_setup(settings, token=TOKEN, hub=hub, ollama=ollama)
    with closing(connect(storage.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM app_settings WHERE key = 'offline_guard_enabled'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM network_events").fetchone()[0] == 0


# The token ----------------------------------------------------------------------------------------------

def test_the_token_is_never_logged_stored_or_shown(
    settings: Settings, storage: PathResolver, hub: FakeHub, ollama: FakeOllama, caplog: pytest.LogCaptureFixture
) -> None:
    hub.fail_download = {"BAAI/bge-m3"}  # the fake puts the token in its error message, as a careless library might
    events: list[ProgressEvent] = []
    with caplog.at_level(logging.DEBUG):
        report = run_setup(settings, token=TOKEN, hub=hub, ollama=ollama, progress=events.append)
    failed = next(r for r in report.results if r.model_key == "embed.bge-m3")
    assert failed.status == "failed" and "***" in failed.message and TOKEN not in failed.message
    everything = json.dumps([vars(r) for r in report.results], default=str) + caplog.text + repr(events)
    assert TOKEN not in everything
    with closing(connect(storage.db_path)) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        dump = "".join(repr(conn.execute(f"SELECT * FROM {t}").fetchall() and [tuple(r) for r in conn.execute(f'SELECT * FROM {t}')]) for t in tables)
    assert TOKEN not in dump
    assert TOKEN not in str(os.environ.get("HF_TOKEN", "")), "the token was never put into the environment either"


# Progress -----------------------------------------------------------------------------------------------

def test_progress_events_cover_checking_downloading_and_done(settings: Settings, hub: FakeHub, ollama: FakeOllama) -> None:
    hub.sizes["BAAI/bge-m3"] = 1_000_000
    events: list[ProgressEvent] = []
    run_setup(settings, token=TOKEN, only=["embed.bge-m3"], hub=hub, ollama=ollama, progress=events.append)
    assert [e.phase for e in events if e.model_key == "embed.bge-m3"] == ["checking", "downloading", "downloading", "done"]
    downloading = [e for e in events if e.phase == "downloading"]
    assert [e.done_bytes for e in downloading] == [500_000, 1_000_000] and downloading[0].total_bytes == 1_000_000
    assert events[-1].message == "downloaded"


def test_format_bytes() -> None:
    assert [format_bytes(n) for n in (0, 999, 1_500, 3_100_000_000, 23_000_000_000_000)] == [
        "0 B", "999 B", "1.5 KB", "3.1 GB", "23.0 TB"]
    assert format_bytes(None) == "size unknown"


def test_a_data_root_that_does_not_exist_yet_is_created(tmp_path: Path, hub: FakeHub, ollama: FakeOllama) -> None:
    from wele.config import load_settings

    fresh = load_settings(env_file=None, data_root=tmp_path / "brand-new" / "local-storage")
    run_setup(fresh, token=TOKEN, only=["embed.bge-m3"], hub=hub, ollama=ollama)
    assert (fresh.data_root / "db" / "wele.sqlite3").is_file()


# OllamaClient against a fake Ollama server --------------------------------------------------------------

@pytest.fixture
def ollama_server() -> Iterator[tuple[str, dict[str, object]]]:
    state: dict[str, object] = {"mode": "ok", "requests": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/tags":
                body = json.dumps({"models": [
                    {"name": "qwen3.5:9b", "digest": "sha256:" + "ab" * 32},
                    {"model": "llama3:8b", "digest": "cd" * 32},
                ]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            state["requests"].append(json.loads(self.rfile.read(length)))  # type: ignore[union-attr]
            if state["mode"] == "missing":
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'{"error": "model not found"}')
                return
            lines = [
                {"status": "pulling manifest"},
                {"status": "pulling abc", "digest": "sha256:abc", "total": 1000, "completed": 250},
                {"status": "pulling abc", "digest": "sha256:abc", "total": 1000, "completed": 1000},
            ]
            lines.append({"error": "pull failed: disk full"} if state["mode"] == "error" else {"status": "success"})
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for line in lines:
                self.wfile.write(json.dumps(line).encode() + b"\n")
                self.wfile.flush()

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", state
    server.shutdown()
    server.server_close()


def test_the_ollama_client_lists_models_with_plain_digests(ollama_server: tuple[str, dict[str, object]]) -> None:
    url, _ = ollama_server
    with OfflineGuard(enabled=True).http_client("ollama") as client:
        assert OllamaClient(url, client).tags() == {"qwen3.5:9b": "ab" * 32, "llama3:8b": "cd" * 32}


def test_the_ollama_client_streams_pull_progress(ollama_server: tuple[str, dict[str, object]]) -> None:
    url, state = ollama_server
    progress: list[tuple[int | None, int | None, str]] = []
    with OfflineGuard(enabled=True).http_client("ollama") as client:
        OllamaClient(url, client).pull("qwen3.5:9b", lambda done, total, status: progress.append((done, total, status)))
    assert progress == [(None, None, "pulling manifest"), (250, 1000, "pulling abc"), (1000, 1000, "pulling abc"),
                        (None, None, "success")]
    assert state["requests"][0]["model"] == "qwen3.5:9b" and state["requests"][0]["stream"] is True  # type: ignore[index]


def test_the_ollama_client_reports_an_error_line(ollama_server: tuple[str, dict[str, object]]) -> None:
    url, state = ollama_server
    state["mode"] = "error"
    with OfflineGuard(enabled=True).http_client("ollama") as client, pytest.raises(SetupError, match="disk full"):
        OllamaClient(url, client).pull("qwen3.5:9b", lambda *args: None)


def test_the_ollama_client_reports_an_unknown_model(ollama_server: tuple[str, dict[str, object]]) -> None:
    url, state = ollama_server
    state["mode"] = "missing"
    with OfflineGuard(enabled=True).http_client("ollama") as client, pytest.raises(SetupError, match="HTTP 404") as caught:
        OllamaClient(url, client).pull("no-such:model", lambda *args: None)
    assert "ollama.com/library" in (caught.value.fix or "")


def test_the_ollama_client_says_how_to_start_ollama() -> None:
    with OfflineGuard(enabled=True).http_client("ollama") as client, pytest.raises(SetupError, match="not reachable") as caught:
        OllamaClient("http://127.0.0.1:1", client).tags()
    assert caught.value.fix == FIX_OLLAMA


def test_the_real_ollama_client_is_loopback_only() -> None:
    from wele.offline_guard import NetworkBlockedError

    with OfflineGuard(enabled=True).http_client("ollama") as client:
        with pytest.raises(SetupError, match="outside this PC") as caught:
            OllamaClient("http://ollama.example.com:11434", client).tags()
        assert isinstance(caught.value.__cause__, NetworkBlockedError)
        assert "127.0.0.1:11434" in (caught.value.fix or "")
