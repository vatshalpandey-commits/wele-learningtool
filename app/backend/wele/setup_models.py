"""``wele setup models``: the one-time model download (runbook section 4, ADR-0011).

This is the only place WeLe goes online for models, and the only code that bypasses the offline
guard, for itself and only while it runs. It reads the model registry and, for every model that is
not already in the local cache:

* downloads Hugging Face models with ``huggingface_hub`` (the token comes from ``HF_TOKEN`` in the
  environment of this command; it is handed to the library and never logged or stored);
* pulls Ollama models through Ollama's pull API (a call to the local Ollama, which does the download);
* runs the download hook that a later prompt registered for models that need more (Surya, IndicLID, ...).

Before downloading anything it checks gated access (IndicConformer) and free disk space; if either
fails it stops and says how to fix it. It records each resolved revision in the ``models`` table, and it
is safe to run again: a model that is already complete is not touched, and an offline re-run works
because completeness is decided from the recorded revision and the local cache.

Outside its two adapters (``HuggingFaceHub``, ``OllamaClient``) everything here is plain logic, so the
tests drive it with fakes and never touch the network.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from wele.config import Settings
from wele.offline_guard import OFFLINE_ENV, NetworkBlockedError, OfflineGuard, sync_loaded_hub
from wele.registry import (
    REGISTRY,
    UNRESOLVED_REVISION,
    ModelSpec,
    effective_model_id,
    get_download_hook,
    get_spec,
    load_download_hooks,
    record_revision,
)
from wele.storage.bootstrap import prepare_storage
from wele.storage.db import connect, transaction

log = logging.getLogger("wele.setup")

Status = Literal["present", "downloaded", "would_download", "skipped", "failed"]
DISK_MARGIN_FRACTION = 0.10
DISK_MARGIN_BYTES = 2_000_000_000

FIX_INTERNET = "Check the internet connection. `wele setup models` is the one command that needs it."
FIX_OLLAMA = "Start the Ollama tray app (it listens on http://127.0.0.1:11434), then run this again."
FIX_DISK = "Free up space, or set HF_HOME to a folder on a bigger drive for this run (the cache moves with it)."


def gated_fix(repo_id: str) -> str:
    return (
        f"Open https://huggingface.co/{repo_id} while signed in and accept the model terms, create a Read token at "
        "https://huggingface.co/settings/tokens, then run this again in a terminal where HF_TOKEN is set to that "
        "token (for this run only; WeLe never stores it)."
    )


def format_bytes(count: int | None) -> str:
    if count is None:
        return "size unknown"
    value = float(count)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    raise AssertionError("unreachable")


class SetupError(Exception):
    """A step failed. ``fix`` says what to do about it (E_MODEL_DOWNLOAD, I21)."""

    def __init__(self, message: str, fix: str | None = None) -> None:
        super().__init__(message)
        self.message, self.fix = message, fix


class AccessDenied(SetupError):
    """Hugging Face refused: the terms are not accepted, or the token is missing or invalid."""


# Adapters -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RepoPlan:
    commit: str
    total_bytes: int
    missing_bytes: int  # what is not in the cache yet; 0 means the model is complete


class HubAdapter(Protocol):
    def cache_dir(self) -> Path: ...

    def cached_revision(self, repo_id: str, ignore_patterns: tuple[str, ...] = ()) -> str | None:
        """The commit of the cached snapshot, from the local cache only (no network), or None."""

    def check_access(self, repo_id: str, token: str | None) -> None:
        """Raise :class:`AccessDenied` unless this token may download ``repo_id``."""

    def plan(self, repo_id: str, ignore_patterns: tuple[str, ...], token: str | None) -> RepoPlan: ...

    def download(
        self, repo_id: str, ignore_patterns: tuple[str, ...], token: str | None, on_bytes: Callable[[int], None]
    ) -> str:
        """Download (or complete) the snapshot. Returns its commit hash."""


class OllamaAdapter(Protocol):
    def tags(self) -> dict[str, str]:
        """``{model name: digest}`` of the models Ollama has (the digest without ``sha256:``)."""

    def pull(self, name: str, on_progress: Callable[[int | None, int | None, str], None]) -> None: ...


def _chain(error: BaseException) -> Iterator[BaseException]:
    """The error and everything it was raised from (``huggingface_hub`` wraps failures in other errors)."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _http_status(error: BaseException) -> int | None:
    for item in _chain(error):
        status = getattr(getattr(item, "response", None), "status_code", None)
        if isinstance(status, int):
            return status
    return None


def _first_line(error: BaseException) -> str:
    """The most useful one-line reason: the innermost error that has a message (the library's own wrapper
    text, such as "Please check your internet connection", says less than the connection error under it)."""
    for item in reversed(list(_chain(error))):
        lines = [line.strip() for line in str(item).splitlines() if line.strip()]
        if lines:
            return f"{type(item).__name__}: {lines[0]}"[:240]
    return type(error).__name__


class HuggingFaceHub:
    """The real Hugging Face adapter. ``huggingface_hub`` is imported on first use, after the offline
    environment was lifted, because the library reads its offline flag when it is imported.

    ``endpoint`` and ``cache_dir`` default to the library's own (huggingface.co and ``HF_HOME``); the tests
    point them at a fake server and a temporary folder."""

    def __init__(self, endpoint: str | None = None, cache_dir: Path | None = None) -> None:
        self._endpoint, self._cache = endpoint, cache_dir

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if self._endpoint is not None:
            options["endpoint"] = self._endpoint
        if self._cache is not None:
            options["cache_dir"] = self._cache
        return options

    def cache_dir(self) -> Path:
        if self._cache is not None:
            return self._cache
        from huggingface_hub import constants

        return Path(constants.HF_HUB_CACHE)

    def cached_revision(self, repo_id: str, ignore_patterns: tuple[str, ...] = ()) -> str | None:
        """The commit of the cached snapshot, from the local cache only. ``ignore_patterns`` must be the ones the
        download used: a snapshot that skipped those files is complete, but only for that file selection."""
        import huggingface_hub

        try:
            path = huggingface_hub.snapshot_download(
                repo_id, local_files_only=True, ignore_patterns=list(ignore_patterns) or None, **self._options()
            )
        except Exception:  # nothing cached, or an incomplete snapshot (IncompleteSnapshotError)
            return None
        return Path(path).name

    def _explain(self, error: Exception, repo_id: str, token: str | None, doing: str) -> SetupError:
        from huggingface_hub import errors

        chain = list(_chain(error))
        if any(isinstance(item, errors.GatedRepoError) for item in chain) or _http_status(error) in (401, 403):
            return AccessDenied(f"{repo_id} is gated and this token has no access to it", gated_fix(repo_id))
        if any(isinstance(item, errors.RepositoryNotFoundError) for item in chain):
            return SetupError(f"{repo_id} was not found on Hugging Face, or the token cannot see it",
                              "Check the model ID in .env (WELE_MODEL_*), and HF_TOKEN for private or gated repositories.")
        return SetupError(f"{doing} {repo_id} failed: {_first_line(error)}", FIX_INTERNET)

    def check_access(self, repo_id: str, token: str | None) -> None:
        import huggingface_hub

        try:
            huggingface_hub.HfApi(endpoint=self._endpoint).auth_check(repo_id, token=token)
        except Exception as error:
            explained = self._explain(error, repo_id, token, "Checking access to")
            if isinstance(explained, AccessDenied) or "not found" in explained.message:
                raise AccessDenied(explained.message, gated_fix(repo_id)) from None
            raise explained from None

    def plan(self, repo_id: str, ignore_patterns: tuple[str, ...], token: str | None) -> RepoPlan:
        import huggingface_hub

        try:
            files = huggingface_hub.snapshot_download(
                repo_id, token=token, ignore_patterns=list(ignore_patterns) or None, dry_run=True, **self._options()
            )
        except Exception as error:
            raise self._explain(error, repo_id, token, "Listing") from None
        total = sum(int(f.file_size or 0) for f in files)
        missing = sum(int(f.file_size or 0) for f in files if f.will_download)
        return RepoPlan(files[0].commit_hash if files else "", total, missing)

    def download(
        self, repo_id: str, ignore_patterns: tuple[str, ...], token: str | None, on_bytes: Callable[[int], None]
    ) -> str:
        import huggingface_hub
        from tqdm.auto import tqdm as base_tqdm

        class Bar(base_tqdm):  # type: ignore[misc, valid-type]  # the library's usual bars, plus a byte count
            def update(self, n: float | None = 1) -> bool | None:
                # The library runs two byte bars for the same bytes; "Reconstructing ..." is the duplicate.
                if getattr(self, "unit", None) == "B" and n and not str(getattr(self, "desc", "")).startswith("Reconstruct"):
                    on_bytes(int(n))
                return super().update(n)

        try:
            path = huggingface_hub.snapshot_download(
                repo_id, token=token, ignore_patterns=list(ignore_patterns) or None, tqdm_class=Bar, **self._options()
            )
        except Exception as error:
            explained = self._explain(error, repo_id, token, "Downloading")
            if not isinstance(explained, AccessDenied):
                explained.fix = FIX_INTERNET + " Running this again resumes the download."
            raise explained from None
        return Path(path).name


class OllamaClient:
    """Talks to the local Ollama (loopback only). Ollama itself does the downloading."""

    def __init__(self, base_url: str, client: httpx.Client) -> None:
        self._base, self._client = base_url.rstrip("/"), client

    def tags(self) -> dict[str, str]:
        try:
            response = self._client.get(f"{self._base}/api/tags", timeout=5.0)
            response.raise_for_status()
        except NetworkBlockedError as error:
            raise self._outside_this_pc() from error
        except httpx.HTTPError as error:
            raise SetupError(f"Ollama is not reachable at {self._base}", FIX_OLLAMA) from error
        found: dict[str, str] = {}
        for item in response.json().get("models", []):
            name = item.get("name") or item.get("model")
            if name:
                found[str(name)] = str(item.get("digest", "")).removeprefix("sha256:")
        return found

    def pull(self, name: str, on_progress: Callable[[int | None, int | None, str], None]) -> None:
        timeout = httpx.Timeout(connect=5.0, read=900.0, write=30.0, pool=5.0)
        body = {"model": name, "name": name, "stream": True}
        try:
            with self._client.stream("POST", f"{self._base}/api/pull", json=body, timeout=timeout) as response:
                if response.status_code >= 400:
                    response.read()
                    raise SetupError(
                        f"Ollama refused to pull {name}: HTTP {response.status_code} {response.text[:200]}",
                        f"Check that {name} is a real model name at https://ollama.com/library",
                    )
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    update = json.loads(line)
                    if update.get("error"):
                        raise SetupError(f"Ollama could not pull {name}: {update['error']}", FIX_INTERNET)
                    on_progress(update.get("completed"), update.get("total"), str(update.get("status", "")))
        except NetworkBlockedError as error:
            raise self._outside_this_pc() from error
        except httpx.HTTPError as error:
            raise SetupError(f"Ollama stopped answering while pulling {name}", FIX_OLLAMA) from error

    def _outside_this_pc(self) -> SetupError:
        return SetupError(
            f"WELE_OLLAMA_URL points outside this PC ({self._base}), and the offline guard only allows localhost",
            "Set WELE_OLLAMA_URL to http://127.0.0.1:11434 (Ollama itself does the downloading)",
        )


# Plan and results ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ProgressEvent:
    model_key: str
    phase: Literal["checking", "downloading", "done"]
    done_bytes: int | None = None
    total_bytes: int | None = None
    message: str = ""


@dataclass
class ModelResult:
    model_key: str
    model_id: str
    status: Status
    revision: str | None = None
    size_bytes: int | None = None  # the size of the whole model
    download_bytes: int | None = None  # what still had to be downloaded
    message: str = ""
    fix: str | None = None


@dataclass
class SetupReport:
    results: list[ModelResult] = field(default_factory=list)
    preflight_problems: list[tuple[str, str | None]] = field(default_factory=list)  # (problem, fix)
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        return not self.preflight_problems and all(r.status != "failed" for r in self.results)

    def by_status(self, status: Status) -> list[ModelResult]:
        return [r for r in self.results if r.status == status]


@dataclass
class DownloadContext:
    """What a download hook receives (:func:`wele.registry.register_download_hook`).

    A hook downloads whatever its model needs and returns a :class:`DownloadOutcome`. It is called on every
    run (not in ``--dry-run``), so it must be safe to run again: when nothing is to be done it returns
    status ``present``. ``progress`` takes a :class:`ProgressEvent`."""

    spec: ModelSpec
    model_id: str
    settings: Settings
    token: str | None
    progress: Callable[[ProgressEvent], None]


@dataclass
class DownloadOutcome:
    status: Status
    revision: str | None = None  # Hugging Face commit, Ollama digest, or file SHA-256
    size_bytes: int | None = None
    message: str = ""
    fix: str | None = None


@dataclass
class _Entry:
    """What inspecting one registry entry found, before anything is downloaded."""

    spec: ModelSpec
    model_id: str
    action: Literal["present", "download", "skip", "fail", "hook"]
    revision: str | None = None
    size_bytes: int | None = None
    download_bytes: int | None = None
    message: str = ""
    fix: str | None = None
    blocking: bool = False  # a gated-access failure stops the whole run
    twin_of: str | None = None  # model_key whose download this entry shares


# Guard bypass -------------------------------------------------------------------------------------------

@contextmanager
def guard_bypassed() -> Iterator[None]:
    """Lift the offline environment while the block runs, then put it back exactly as it was.

    Model setup is the one thing that may go online. The guard setting is not switched off and its
    HTTP clients stay loopback-only; only the flags that keep ``huggingface_hub`` offline are lifted."""
    saved = {name: os.environ.get(name) for name in OFFLINE_ENV}
    OfflineGuard.release_environment()
    try:
        yield
    finally:
        restored = {name: value for name, value in saved.items() if value is not None}
        os.environ.update(restored)
        if restored:
            sync_loaded_hub(offline=True)


def _redact(text: str, token: str | None) -> str:
    return text.replace(token, "***") if token else text


# The work -----------------------------------------------------------------------------------------------

def select_models(only: list[str] | None = None) -> list[ModelSpec]:
    """Every registry entry, or just ``only`` (which may name an optional model on purpose)."""
    return [get_spec(key) for key in only] if only else list(REGISTRY)


def run_setup(
    settings: Settings,
    *,
    token: str | None = None,
    include_optional: bool = False,
    only: list[str] | None = None,
    dry_run: bool = False,
    hub: HubAdapter | None = None,
    ollama: OllamaAdapter | None = None,
    progress: Callable[[ProgressEvent], None] | None = None,
) -> SetupReport:
    """Download every registered model that is not in the local cache. See the module docstring.

    ``dry_run`` plans only: it changes nothing and downloads nothing, but it does ask Hugging Face what
    each model weighs, so it needs the internet too."""
    load_download_hooks()
    hub = hub or HuggingFaceHub()
    emit = progress or (lambda event: None)
    token = token or None
    report = SetupReport(dry_run=dry_run)
    storage = prepare_storage(settings)
    with closing(connect(storage.resolver.db_path)) as conn:
        recorded = {r["model_key"]: r["revision"] for r in conn.execute("SELECT model_key, revision FROM models")}
    own_client: httpx.Client | None = None
    if ollama is None:
        own_client = OfflineGuard(enabled=True).http_client("ollama")
        ollama = OllamaClient(settings.ollama_url, own_client)
    try:
        with guard_bypassed():
            entries = _inspect_all(settings, select_models(only), include_optional or bool(only), recorded, hub,
                                   ollama, token, emit)
            report.preflight_problems = _preflight(entries, hub)
            if dry_run or report.preflight_problems:
                report.results = [_planned(entry, dry_run) for entry in entries]
                return report
            _execute(settings, storage.resolver.db_path, entries, hub, ollama, token, emit, report)
    finally:
        if own_client is not None:
            own_client.close()
    return report


def _planned(entry: _Entry, dry_run: bool) -> ModelResult:
    statuses: dict[str, Status] = {"present": "present", "skip": "skipped", "fail": "failed",
                      "download": "would_download", "hook": "would_download"}
    status = statuses[entry.action]
    message = entry.message
    if not dry_run and status == "would_download":  # blocked by a preflight problem
        status, message = "skipped", "not downloaded: fix the problems above first"
    return ModelResult(entry.spec.model_key, entry.model_id, status, entry.revision, entry.size_bytes,
                       entry.download_bytes, message, entry.fix)


def _inspect_all(
    settings: Settings, specs: list[ModelSpec], wanted_optional: bool, recorded: dict[str, str],
    hub: HubAdapter, ollama: OllamaAdapter, token: str | None, emit: Callable[[ProgressEvent], None],
) -> list[_Entry]:
    entries: list[_Entry] = []
    tags: dict[str, str] | SetupError | None = None
    by_repo: dict[str, _Entry] = {}
    for spec in specs:
        model_id = effective_model_id(spec, settings)
        emit(ProgressEvent(spec.model_key, "checking", message=model_id))
        hook = get_download_hook(spec.model_key)
        if spec.source == "bundled" and hook is not None:  # ships in a package: the hook only looks, so dry runs call it too
            outcome: DownloadOutcome = hook(DownloadContext(spec, model_id, settings, None, emit))
            entries.append(_Entry(spec, model_id, "present" if outcome.status == "present" else "fail", outcome.revision,
                                  outcome.size_bytes, 0, outcome.message, outcome.fix))
        elif hook is not None:
            entries.append(_Entry(spec, model_id, "hook", size_bytes=spec.approx_size_bytes,
                                  message="handled by its registered download hook"))
        elif spec.source == "huggingface":
            twin = by_repo.get(model_id)
            if twin is not None:  # lid.whisper-large-v3 and asr.whisper-large-v3 use one repository
                entries.append(_Entry(spec, model_id, twin.action, twin.revision, twin.size_bytes, 0,
                                      f"same files as {twin.spec.model_key}", twin.fix, twin.blocking,
                                      twin.spec.model_key))
            else:
                entry = _inspect_hf(spec, model_id, recorded.get(spec.model_key), hub, token)
                by_repo[model_id] = entry
                entries.append(entry)
        elif spec.source == "ollama":
            if tags is None:
                try:
                    tags = ollama.tags()
                except SetupError as error:
                    tags = error
            entries.append(_inspect_ollama(spec, model_id, tags, wanted_optional))
        elif spec.source == "bundled":
            entries.append(_Entry(spec, model_id, "skip", message=(
                f"ships inside its Python package, so there is nothing to download (the {spec.hook_module} module adds the package)")))
        elif spec.source == "system":
            entries.append(_Entry(spec, model_id, "skip",
                                  message="installed on this PC, not downloaded; `wele doctor` checks it"))
        else:  # "custom" and nobody registered the hook yet
            entries.append(_Entry(spec, model_id, "skip",
                                  message=f"download hook not registered yet (the {spec.hook_module} module adds it)"))
    return entries


def _inspect_hf(spec: ModelSpec, model_id: str, recorded: str | None, hub: HubAdapter, token: str | None) -> _Entry:
    resolved = recorded if recorded and recorded != UNRESOLVED_REVISION else None
    if resolved is not None and hub.cached_revision(model_id, spec.hf_ignore_patterns) == resolved:
        # Complete and recorded earlier: decided from the local cache alone, so this works offline.
        return _Entry(spec, model_id, "present", resolved, spec.approx_size_bytes, 0, "already in the local cache")
    if resolved is None:
        # Not recorded in this data root (a new data root on a PC that already has the models): a complete snapshot in
        # the local cache is recorded as it is, with no network call and no token.
        cached = hub.cached_revision(model_id, spec.hf_ignore_patterns)
        if cached:
            return _Entry(spec, model_id, "present", cached, spec.approx_size_bytes, 0,
                          "already in the local cache (revision recorded now)")
    try:
        if spec.gated:
            hub.check_access(model_id, token)
        plan = hub.plan(model_id, spec.hf_ignore_patterns, token)
    except SetupError as error:
        return _Entry(spec, model_id, "fail", message=_redact(error.message, token), fix=error.fix,
                      blocking=isinstance(error, AccessDenied))
    if plan.missing_bytes == 0:
        note = "already in the local cache" + ("" if resolved else " (revision recorded now)")
        return _Entry(spec, model_id, "present", plan.commit, plan.total_bytes, 0, note)
    return _Entry(spec, model_id, "download", plan.commit, plan.total_bytes, plan.missing_bytes,
                  f"{format_bytes(plan.missing_bytes)} to download")


def _inspect_ollama(
    spec: ModelSpec, model_id: str, tags: dict[str, str] | SetupError, wanted_optional: bool
) -> _Entry:
    if isinstance(tags, SetupError):
        if spec.optional and not wanted_optional:
            return _Entry(spec, model_id, "skip", message="optional (deep mode); Ollama is not running")
        return _Entry(spec, model_id, "fail", message=tags.message, fix=tags.fix)
    digest = tags.get(model_id)
    if digest:
        return _Entry(spec, model_id, "present", digest, spec.approx_size_bytes, 0, "already in Ollama")
    if spec.optional and not wanted_optional:
        return _Entry(spec, model_id, "skip", message="optional (deep mode), not downloaded; use --include-optional")
    return _Entry(spec, model_id, "download", None, spec.approx_size_bytes, spec.approx_size_bytes,
                  f"about {format_bytes(spec.approx_size_bytes)} to pull through Ollama")


def _preflight(entries: list[_Entry], hub: HubAdapter) -> list[tuple[str, str | None]]:
    """Gated access and free disk space, checked before anything is downloaded. A problem here stops the run."""
    problems: list[tuple[str, str | None]] = [
        (f"{e.spec.model_key}: {e.message}", e.fix) for e in entries if e.action == "fail" and e.blocking
    ]
    to_download = [e for e in entries if e.action == "download" and e.twin_of is None]
    needs: dict[str, tuple[Path, int, list[str]]] = {}  # drive -> (a path on it, bytes needed, what)
    for entry in to_download:
        place, what = (hub.cache_dir(), "the Hugging Face cache") if entry.spec.source == "huggingface" else (
            Path.home(), "Ollama's models")
        drive = os.path.splitdrive(os.path.abspath(place))[0].upper() or "/"
        path, total, labels = needs.get(drive, (place, 0, []))
        needs[drive] = (path, total + (entry.download_bytes or 0), labels if what in labels else [*labels, what])
    for path, total, labels in needs.values():
        required = int(total * (1 + DISK_MARGIN_FRACTION)) + DISK_MARGIN_BYTES
        free = _free_bytes(path)
        if free < required:
            problems.append((
                f"not enough free disk space for {' and '.join(labels)}: about {format_bytes(required)} are needed "
                f"(with a margin), {format_bytes(free)} are free on {path.anchor or path}",
                FIX_DISK,
            ))
    return problems


def _free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _execute(
    settings: Settings, db_path: Path, entries: list[_Entry], hub: HubAdapter, ollama: OllamaAdapter,
    token: str | None, emit: Callable[[ProgressEvent], None], report: SetupReport,
) -> None:
    done: dict[str, ModelResult] = {}
    for entry in entries:
        key = entry.spec.model_key
        if entry.twin_of is not None:  # the shared download already ran (or failed) under the other key
            first = done[entry.twin_of]
            status: Status = "present" if first.status in ("present", "downloaded") else first.status
            result = ModelResult(key, entry.model_id, status, first.revision, first.size_bytes, 0,
                                 f"same files as {entry.twin_of}", first.fix)
        else:
            result = _execute_one(settings, entry, hub, ollama, token, emit)
        done[key] = result
        if result.status in ("present", "downloaded") and result.revision:
            _record(db_path, result)
        report.results.append(result)
        emit(ProgressEvent(key, "done", message=result.status))


def _execute_one(
    settings: Settings, entry: _Entry, hub: HubAdapter, ollama: OllamaAdapter, token: str | None,
    emit: Callable[[ProgressEvent], None],
) -> ModelResult:
    spec, model_id = entry.spec, entry.model_id
    result = ModelResult(spec.model_key, model_id, "present", entry.revision, entry.size_bytes, entry.download_bytes,
                         entry.message, entry.fix)
    if entry.action == "present":
        return result
    if entry.action in ("skip", "fail"):
        result.status = "skipped" if entry.action == "skip" else "failed"
        return result
    try:
        if entry.action == "hook":
            hook = get_download_hook(spec.model_key)
            assert hook is not None
            outcome: DownloadOutcome = hook(DownloadContext(spec, model_id, settings, token, emit))
            return ModelResult(spec.model_key, model_id, outcome.status, outcome.revision, outcome.size_bytes, None,
                               _redact(outcome.message, token), outcome.fix)
        if spec.source == "huggingface":
            seen = {"bytes": 0}

            def on_bytes(count: int) -> None:
                seen["bytes"] += count
                emit(ProgressEvent(spec.model_key, "downloading", seen["bytes"], entry.download_bytes, model_id))

            commit = hub.download(model_id, spec.hf_ignore_patterns, token, on_bytes)
            result.status, result.revision = "downloaded", commit
            result.message = f"downloaded {format_bytes(entry.download_bytes)}"
            return result
        if spec.source == "ollama":
            last = {"time": 0.0}

            def on_progress(done_bytes: int | None, total: int | None, status: str) -> None:
                now = time.monotonic()
                if now - last["time"] >= 1.0:
                    last["time"] = now
                    emit(ProgressEvent(spec.model_key, "downloading", done_bytes, total, status))

            ollama.pull(model_id, on_progress)
            digest = ollama.tags().get(model_id, "")
            if not digest:
                raise SetupError(f"Ollama has no {model_id} after the pull", FIX_OLLAMA)
            result.status, result.revision, result.message = "downloaded", digest, "pulled through Ollama"
            return result
        raise SetupError(f"There is no way to download a {spec.source} model")
    except SetupError as error:
        message = _redact(error.message, token)
        log.error("Downloading %s failed: %s", spec.model_key, message)
        result.status, result.message, result.fix = "failed", message, error.fix
        return result


def _record(db_path: Path, result: ModelResult) -> None:
    """Write the resolved revision to the ``models`` table. Does nothing if it is already recorded."""
    with closing(connect(db_path)) as conn:
        row = conn.execute("SELECT revision FROM models WHERE model_key = ?", (result.model_key,)).fetchone()
        if row is not None and result.revision and row["revision"] != result.revision:
            with transaction(conn):
                record_revision(conn, result.model_key, result.revision)


__all__ = [
    "AccessDenied", "DownloadContext", "DownloadOutcome", "HubAdapter", "HuggingFaceHub", "ModelResult",
    "OllamaAdapter", "OllamaClient", "ProgressEvent", "RepoPlan", "SetupError", "SetupReport", "format_bytes",
    "guard_bypassed", "run_setup",
]
