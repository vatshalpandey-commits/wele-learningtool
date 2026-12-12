"""Offline guard (I7, AD-07): nothing leaves this PC at runtime.

The only exception is yt-dlp fetching a YouTube URL the user submitted. Models are downloaded once,
by ``wele setup models``, which bypasses the guard for itself only.

Three layers:

1. **Environment.** When the guard is enabled, ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1`` are
   set before any ML library is imported (:func:`start_guard` runs first in every entry point), so the
   model libraries load from the local cache and never call out.
2. **One HTTP client factory.** Every HTTP client in WeLe comes from :meth:`OfflineGuard.http_client`
   (or :meth:`async_http_client`). It only talks to loopback hosts (``localhost``, ``127.0.0.0/8``,
   ``::1``) and to hosts on the per-job allowlist; anything else raises :class:`NetworkBlockedError`
   and is recorded in ``network_events``.
3. **Self-test.** At startup :meth:`OfflineGuard.self_test` proves the guard blocks and allows what it
   should, without touching the network. ``/api/v1/health`` reports the result.

Per-job allowlist: ``with guard.open_for_job(["www.youtube.com", "*.googlevideo.com"], job_id=...):``
opens exactly those hosts for the duration of the block (the ingestion code uses it around yt-dlp) and records
each one in ``network_events`` as ``allowed`` with the reason ``user_submitted_url``.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import sqlite3
import ssl
import sys
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from wele.storage.app_settings import read_value_if_available
from wele.storage.db import connect
from wele.timeutil import to_iso, utc_now, utc_now_iso

log = logging.getLogger("wele.offline_guard")

OFFLINE_ENV: dict[str, str] = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
SELF_TEST_REASON = "self_test"  # self-test probes are never counted as blocked attempts
_ML_MODULES = ("torch", "transformers", "huggingface_hub", "ctranslate2", "faster_whisper")


@lru_cache(maxsize=1)
def _ssl_context() -> ssl.SSLContext:
    """One TLS context for every guarded client. Building it loads the CA bundle (about a second on
    Windows), so it is built once per process and only when a request is actually allowed through."""
    return httpx.create_ssl_context()


class NetworkBlockedError(httpx.TransportError):
    """The offline guard refused a connection to a host that is not on this PC."""


def is_loopback_host(host: str | None) -> bool:
    """``localhost``, ``127.0.0.0/8`` and ``::1`` (also as an IPv4-mapped IPv6 address). Nothing else."""
    if not host:
        return False
    host = host.strip().strip("[]").rstrip(".").lower()
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback


def _host_matches(entry: str, host: str) -> bool:
    entry, host = entry.lower().rstrip("."), host.lower().rstrip(".")
    if entry.startswith("*."):
        return host.endswith(entry[1:])  # "*.googlevideo.com" matches "r1---x.googlevideo.com"
    return host == entry


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str  # loopback | user_submitted_url | guard_disabled | offline_guard
    destination: str


@dataclass(frozen=True)
class SelfTestCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class SelfTestResult:
    passed: bool
    checks: tuple[SelfTestCheck, ...]
    ran_at: str

    def summary(self) -> str:
        return "; ".join(f"{c.name}: {'ok' if c.passed else 'FAILED - ' + c.detail}" for c in self.checks)


@dataclass
class _JobAllowance:
    hosts: tuple[str, ...]
    reason: str
    job_id: str | None


class GuardedTransport(httpx.BaseTransport):
    def __init__(
        self, guard: OfflineGuard, component: str, inner: httpx.BaseTransport | None = None, *, record: bool = True
    ) -> None:
        self._guard, self._component, self._record = guard, component, record
        self._inner = inner  # created on first use, so a blocked request never pays for a TLS context
        self._lock = threading.Lock()

    def _transport(self) -> httpx.BaseTransport:
        with self._lock:
            if self._inner is None:
                self._inner = httpx.HTTPTransport(verify=_ssl_context())
            return self._inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self._guard._enforce(self._component, request, record=self._record)
        return self._transport().handle_request(request)

    def close(self) -> None:
        if self._inner is not None:
            self._inner.close()


class AsyncGuardedTransport(httpx.AsyncBaseTransport):
    def __init__(
        self, guard: OfflineGuard, component: str, inner: httpx.AsyncBaseTransport | None = None, *, record: bool = True
    ) -> None:
        self._guard, self._component, self._record = guard, component, record
        self._inner = inner

    def _transport(self) -> httpx.AsyncBaseTransport:
        if self._inner is None:
            self._inner = httpx.AsyncHTTPTransport(verify=_ssl_context())
        return self._inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self._guard._enforce(self._component, request, record=self._record)
        return await self._transport().handle_async_request(request)

    async def aclose(self) -> None:
        if self._inner is not None:
            await self._inner.aclose()


class OfflineGuard:
    def __init__(self, *, enabled: bool = True, db_path: Path | str | None = None) -> None:
        self.enabled = enabled
        self._db_path = db_path
        self._lock = threading.Lock()
        self._allowances: list[_JobAllowance] = []
        self.last_self_test: SelfTestResult | None = None

    # Environment ----------------------------------------------------------------------------------------
    def apply_environment(self) -> None:
        """Put model libraries in offline mode. Call before any ML library is imported."""
        if not self.enabled:
            return
        loaded = [name for name in _ML_MODULES if name in sys.modules]
        if loaded:
            log.warning("ML libraries were imported before the offline guard started: %s", ", ".join(loaded))
        os.environ.update(OFFLINE_ENV)
        sync_loaded_hub(offline=True)

    @staticmethod
    def release_environment() -> None:
        """Take the process out of offline mode. Only ``wele setup models`` does this, for itself."""
        for name in OFFLINE_ENV:
            os.environ.pop(name, None)
        sync_loaded_hub(offline=False)

    # Decisions ------------------------------------------------------------------------------------------
    def check(self, component: str, host: str | None, port: int | None = None, *, record: bool = True) -> Decision:
        destination = f"{host}:{port}" if port else str(host)
        if is_loopback_host(host):
            return Decision(True, "loopback", destination)  # traffic inside this PC is not network use
        if not self.enabled:
            self._record(component, destination, "allowed", "guard_disabled", record)
            return Decision(True, "guard_disabled", destination)
        with self._lock:
            allowance = next(
                (a for a in reversed(self._allowances) if any(_host_matches(h, str(host)) for h in a.hosts)), None
            )
        if allowance is not None:
            self._record(component, destination, "allowed", allowance.reason, record)
            return Decision(True, allowance.reason, destination)
        self._record(component, destination, "blocked", "offline_guard", record)
        return Decision(False, "offline_guard", destination)

    def _enforce(self, component: str, request: httpx.Request, *, record: bool = True) -> None:
        decision = self.check(component, request.url.host, request.url.port, record=record)
        if not decision.allowed:
            raise NetworkBlockedError(
                f"Offline guard: {component} may not connect to {decision.destination}. WeLe only talks to "
                "this PC (localhost) at runtime. Models are downloaded by `wele setup models`.",
                request=request,
            )

    @contextmanager
    def open_for_job(
        self,
        hosts: Iterable[str],
        *,
        component: str = "yt-dlp",
        reason: str = "user_submitted_url",
        job_id: str | None = None,
    ) -> Iterator[None]:
        """Allow ``hosts`` (and ``*.suffix`` patterns) for the duration of the block, for one job.

        Each host is recorded in ``network_events`` as ``allowed`` when the block opens, because a
        subprocess such as yt-dlp makes its own connections that this process cannot intercept.
        """
        allowance = _JobAllowance(tuple(hosts), reason, job_id)
        for host in allowance.hosts:
            self._record(component, host, "allowed", reason, True)
        with self._lock:
            self._allowances.append(allowance)
        try:
            yield
        finally:
            with self._lock:
                self._allowances.remove(allowance)

    # HTTP clients ---------------------------------------------------------------------------------------
    def http_client(self, component: str, **kwargs: Any) -> httpx.Client:
        """The one way to get an HTTP client. ``component`` (for example ``qdrant``) labels blocked attempts."""
        _reject_unsafe_options(kwargs)
        kwargs.setdefault("timeout", 10.0)
        return httpx.Client(transport=GuardedTransport(self, component), trust_env=False, **kwargs)

    def async_http_client(self, component: str, **kwargs: Any) -> httpx.AsyncClient:
        _reject_unsafe_options(kwargs)
        kwargs.setdefault("timeout", 10.0)
        return httpx.AsyncClient(transport=AsyncGuardedTransport(self, component), trust_env=False, **kwargs)

    # network_events -------------------------------------------------------------------------------------
    def _record(self, component: str, destination: str, action: str, reason: str, record: bool) -> None:
        if not record or self._db_path is None:
            return
        try:
            conn = connect(self._db_path)
            try:
                conn.execute(
                    "INSERT INTO network_events (component, destination, action, reason, created_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (component, destination, action, reason, utc_now_iso()),
                )
            finally:
                conn.close()
        except sqlite3.Error as error:  # never let bookkeeping hide the real decision
            log.warning("Could not record the %s connection to %s: %s", action, destination, error)

    def blocked_last_24h(self) -> int:
        if self._db_path is None:
            return 0
        cutoff = to_iso(utc_now() - timedelta(hours=24))
        try:
            conn = connect(self._db_path, read_only=True)
            try:
                row = conn.execute(
                    "SELECT COUNT(*) FROM network_events WHERE action = 'blocked' AND reason != ? AND created_at >= ?",
                    (SELF_TEST_REASON, cutoff),
                ).fetchone()
            finally:
                conn.close()
        except sqlite3.Error:
            return 0
        return int(row[0])

    # Self-test ------------------------------------------------------------------------------------------
    def self_test(self) -> SelfTestResult:
        """Prove the guard works, with no real connections. Stores and returns the result."""
        checks: list[SelfTestCheck] = []

        def add(name: str, passed: bool, detail: str = "") -> None:
            checks.append(SelfTestCheck(name, passed, detail))

        if not self.enabled:
            add("guard", True, "switched off in Settings; nothing to test")
        else:
            missing = [f"{k}=1" for k, v in OFFLINE_ENV.items() if os.environ.get(k) != v]
            add("model libraries offline", not missing, f"not set: {', '.join(missing)}" if missing else "")

            reached: list[str] = []

            def handler(request: httpx.Request) -> httpx.Response:
                reached.append(str(request.url.host))
                return httpx.Response(204)

            def probe(url: str) -> str:
                client = httpx.Client(
                    transport=GuardedTransport(self, "self_test", httpx.MockTransport(handler), record=False),
                    trust_env=False,
                )
                try:
                    return str(client.get(url).status_code)
                except NetworkBlockedError:
                    return "blocked"
                finally:
                    client.close()

            outcome = probe("http://offline-guard-self-test.invalid/")
            add("external host blocked", outcome == "blocked" and not reached, f"got {outcome}, reached {reached}")
            reached.clear()
            outcome = probe("http://127.0.0.1:1/")
            add("loopback allowed", outcome == "204" and reached == ["127.0.0.1"], f"got {outcome}")
            reached.clear()
            with self.open_for_job([], component=SELF_TEST_REASON):  # an empty allowlist must open nothing
                still_blocked = probe("http://offline-guard-self-test.invalid/") == "blocked"
            add("empty allowlist opens nothing", still_blocked)
            allowance = _JobAllowance(("offline-guard-self-test.invalid",), SELF_TEST_REASON, None)
            with self._lock:
                self._allowances.append(allowance)
            try:
                opened = probe("http://offline-guard-self-test.invalid/") == "204"
            finally:
                with self._lock:
                    self._allowances.remove(allowance)
            closed = probe("http://offline-guard-self-test.invalid/") == "blocked"
            add("per-job allowlist opens and closes", opened and closed)
            add("recording works", self._self_test_recording())

        result = SelfTestResult(all(c.passed for c in checks), tuple(checks), utc_now_iso())
        self.last_self_test = result
        if not result.passed:
            log.error("Offline guard self-test FAILED: %s", result.summary())
        else:
            log.info("Offline guard self-test passed")
        return result

    def _self_test_recording(self) -> bool:
        if self._db_path is None:
            return True
        try:
            conn = connect(self._db_path)
            try:
                conn.execute(
                    "INSERT INTO network_events (component, destination, action, reason) VALUES ('self_test', 'x', 'blocked', ?)",
                    (SELF_TEST_REASON,),
                )
                conn.execute("DELETE FROM network_events WHERE reason = ?", (SELF_TEST_REASON,))
            finally:
                conn.close()
        except sqlite3.Error:
            return False
        return True


def _reject_unsafe_options(kwargs: dict[str, Any]) -> None:
    forbidden = {"transport", "mounts", "proxy", "proxies", "trust_env"} & kwargs.keys()
    if forbidden:
        raise ValueError(f"The offline guard owns {', '.join(sorted(forbidden))}; do not pass it to http_client()")


def sync_loaded_hub(*, offline: bool) -> None:
    """``huggingface_hub`` reads its offline flag when it is imported; update it if it already was.
    (Public because ``wele setup models`` lifts and restores the flag around its downloads.)"""
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None and hasattr(constants, "HF_HUB_OFFLINE"):
        constants.HF_HUB_OFFLINE = offline  # type: ignore[attr-defined]


# Process-wide guard -------------------------------------------------------------------------------------

_installed: OfflineGuard | None = None


def start_guard(settings: Any, *, db_path: Path | str | None = None) -> OfflineGuard:
    """First thing every entry point does: read the on/off setting, set the offline environment, install
    the process-wide guard. Runs before any ML library is imported."""
    from wele.storage.paths import PathResolver

    path = db_path or PathResolver.from_settings(settings).db_path
    enabled = bool(read_value_if_available(path, "offline_guard_enabled"))
    guard = OfflineGuard(enabled=enabled, db_path=path)
    guard.apply_environment()
    install_guard(guard)
    return guard


def install_guard(guard: OfflineGuard | None) -> None:
    global _installed
    _installed = guard


def current_guard() -> OfflineGuard:
    if _installed is None:
        raise RuntimeError("The offline guard has not been started (call wele.offline_guard.start_guard first)")
    return _installed


def http_client(component: str, **kwargs: Any) -> httpx.Client:
    """An HTTP client from the process-wide guard. Loopback and allowlisted hosts only."""
    return current_guard().http_client(component, **kwargs)


def async_http_client(component: str, **kwargs: Any) -> httpx.AsyncClient:
    return current_guard().async_http_client(component, **kwargs)


__all__ = [
    "AsyncGuardedTransport", "Decision", "GuardedTransport", "NetworkBlockedError", "OfflineGuard", "SelfTestCheck",
    "SelfTestResult", "async_http_client", "current_guard", "http_client", "install_guard", "is_loopback_host",
    "start_guard", "sync_loaded_hub",
]
