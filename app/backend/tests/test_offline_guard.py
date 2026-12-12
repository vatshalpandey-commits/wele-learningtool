from __future__ import annotations

import asyncio
import http.server
import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing

import httpx
import pytest

from wele import offline_guard as og
from wele.config import Settings
from wele.offline_guard import GuardedTransport, NetworkBlockedError, OfflineGuard, is_loopback_host
from wele.storage.app_settings import set_values
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.timeutil import to_iso, utc_now


@pytest.fixture
def guard(storage: PathResolver) -> OfflineGuard:
    return OfflineGuard(enabled=True, db_path=storage.db_path)


def events(storage: PathResolver) -> list[sqlite3.Row]:
    with closing(connect(storage.db_path)) as conn:
        return conn.execute("SELECT * FROM network_events ORDER BY event_id").fetchall()


@pytest.fixture
def local_server() -> Iterator[str]:
    """A real server on 127.0.0.1: /ok answers 200, /away redirects to a host outside this PC."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/away":
                self.send_response(302)
                self.send_header("Location", "http://example.com/elsewhere")
                self.end_headers()
            else:
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


# Hosts ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "host", ["localhost", "LOCALHOST", "localhost.", "127.0.0.1", "127.1.2.3", "::1", "[::1]", "::ffff:127.0.0.1"]
)
def test_loopback_hosts(host: str) -> None:
    assert is_loopback_host(host)


@pytest.mark.parametrize(
    "host",
    ["example.com", "huggingface.co", "0.0.0.0", "192.168.1.5", "10.0.0.1", "169.254.1.1", "foo.localhost",
     "127.0.0.1.evil.com", "localhost.evil.com", "", None, "::", "8.8.8.8"],
)
def test_other_hosts_are_not_loopback(host: str | None) -> None:
    assert not is_loopback_host(host)


# Environment ----------------------------------------------------------------------------------------------

def test_enabled_guard_puts_model_libraries_offline(guard: OfflineGuard) -> None:
    guard.apply_environment()
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_disabled_guard_leaves_the_environment_alone() -> None:
    OfflineGuard(enabled=False).apply_environment()
    assert "HF_HUB_OFFLINE" not in os.environ


def test_release_environment_clears_the_flags() -> None:
    OfflineGuard(enabled=True).apply_environment()
    OfflineGuard.release_environment()
    assert "HF_HUB_OFFLINE" not in os.environ and "TRANSFORMERS_OFFLINE" not in os.environ


def test_an_already_imported_hub_is_switched_too() -> None:
    import huggingface_hub.constants as constants

    before = constants.HF_HUB_OFFLINE
    try:
        OfflineGuard(enabled=True).apply_environment()
        assert constants.HF_HUB_OFFLINE is True
        OfflineGuard.release_environment()
        assert constants.HF_HUB_OFFLINE is False
    finally:
        constants.HF_HUB_OFFLINE = before


# HTTP client factory --------------------------------------------------------------------------------------

def test_external_requests_are_blocked_and_recorded(guard: OfflineGuard, storage: PathResolver) -> None:
    with guard.http_client("huggingface_hub") as client:
        with pytest.raises(NetworkBlockedError, match="huggingface.co"):
            client.get("https://huggingface.co/BAAI/bge-m3/resolve/main/config.json")
    (event,) = events(storage)
    assert (event["component"], event["destination"], event["action"], event["reason"]) == (
        "huggingface_hub", "huggingface.co", "blocked", "offline_guard",
    )
    assert event["created_at"].endswith("Z")


def test_the_port_is_part_of_the_destination(guard: OfflineGuard, storage: PathResolver) -> None:
    with guard.http_client("qdrant") as client, pytest.raises(NetworkBlockedError):
        client.get("http://qdrant.example.net:6333/readyz")
    assert events(storage)[0]["destination"] == "qdrant.example.net:6333"


def test_loopback_requests_pass_and_are_not_recorded(guard: OfflineGuard, local_server: str, storage: PathResolver) -> None:
    with guard.http_client("ollama") as client:
        response = client.get(f"{local_server}/ok")
    assert (response.status_code, response.text) == (200, "ok")
    assert events(storage) == []  # traffic inside this PC is not network use


def test_a_redirect_to_an_outside_host_is_blocked(guard: OfflineGuard, local_server: str, storage: PathResolver) -> None:
    with guard.http_client("ollama", follow_redirects=True) as client:
        with pytest.raises(NetworkBlockedError, match="example.com"):
            client.get(f"{local_server}/away")
    assert [e["destination"] for e in events(storage)] == ["example.com"]


def test_the_async_client_is_guarded_too(guard: OfflineGuard, storage: PathResolver) -> None:
    async def go() -> None:
        async with guard.async_http_client("qdrant") as client:
            with pytest.raises(NetworkBlockedError):
                await client.get("https://example.com/")

    asyncio.run(go())
    assert [e["action"] for e in events(storage)] == ["blocked"]


@pytest.mark.parametrize("option", ["transport", "mounts", "proxy", "trust_env"])
def test_the_factory_owns_the_transport_and_proxy_settings(guard: OfflineGuard, option: str) -> None:
    with pytest.raises(ValueError, match="offline guard owns"):
        guard.http_client("x", **{option: None})


def test_environment_proxies_are_ignored(guard: OfflineGuard, monkeypatch: pytest.MonkeyPatch, local_server: str) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example.com:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.example.com:3128")
    with guard.http_client("ollama") as client:
        assert client.get(f"{local_server}/ok").status_code == 200  # went straight to localhost


def test_a_guard_that_is_switched_off_allows_and_records_everything(storage: PathResolver) -> None:
    guard = OfflineGuard(enabled=False, db_path=storage.db_path)
    decision = guard.check("pip", "pypi.org", 443)
    assert decision.allowed and decision.reason == "guard_disabled"
    assert [(e["action"], e["reason"]) for e in events(storage)] == [("allowed", "guard_disabled")]


# Per-job allowlist ----------------------------------------------------------------------------------------

def test_the_per_job_allowlist_opens_only_its_hosts_and_only_for_the_job(guard: OfflineGuard, storage: PathResolver) -> None:
    assert not guard.check("yt-dlp", "www.youtube.com", record=False).allowed
    with guard.open_for_job(["www.youtube.com", "*.googlevideo.com"], job_id="job-1"):
        assert guard.check("yt-dlp", "www.youtube.com").allowed
        assert guard.check("yt-dlp", "WWW.YOUTUBE.COM").allowed
        assert guard.check("yt-dlp", "rr1---sn-abc.googlevideo.com").allowed
        assert not guard.check("yt-dlp", "googlevideo.com.evil.net", record=False).allowed
        assert not guard.check("yt-dlp", "example.com", record=False).allowed
        assert not guard.check("yt-dlp", "youtube.com", record=False).allowed  # exact hosts only
    assert not guard.check("yt-dlp", "www.youtube.com", record=False).allowed  # closed again
    rows = events(storage)
    opened = [(e["component"], e["destination"], e["action"], e["reason"]) for e in rows[:2]]
    assert opened == [
        ("yt-dlp", "www.youtube.com", "allowed", "user_submitted_url"),
        ("yt-dlp", "*.googlevideo.com", "allowed", "user_submitted_url"),
    ]


def test_the_allowlist_closes_even_when_the_job_fails(guard: OfflineGuard) -> None:
    with pytest.raises(RuntimeError), guard.open_for_job(["www.youtube.com"]):
        raise RuntimeError("download failed")
    assert not guard.check("yt-dlp", "www.youtube.com", record=False).allowed


def test_allowlists_for_two_jobs_do_not_leak_into_each_other(guard: OfflineGuard) -> None:
    with guard.open_for_job(["a.example"]):
        with guard.open_for_job(["b.example"]):
            assert guard.check("x", "a.example", record=False).allowed and guard.check("x", "b.example", record=False).allowed
        assert guard.check("x", "a.example", record=False).allowed
        assert not guard.check("x", "b.example", record=False).allowed


def test_a_client_made_by_the_factory_honours_the_allowlist(guard: OfflineGuard, storage: PathResolver) -> None:
    seen: list[str] = []
    transport = GuardedTransport(guard, "yt-dlp", httpx.MockTransport(lambda r: seen.append(r.url.host) or httpx.Response(200)))
    with httpx.Client(transport=transport) as client:
        with guard.open_for_job(["www.youtube.com"]):
            assert client.get("https://www.youtube.com/watch?v=abc").status_code == 200
        with pytest.raises(NetworkBlockedError):
            client.get("https://www.youtube.com/watch?v=abc")
    assert seen == ["www.youtube.com"]


# Counting -------------------------------------------------------------------------------------------------

def test_blocked_attempts_of_the_last_24_hours_are_counted(guard: OfflineGuard, storage: PathResolver) -> None:
    with closing(connect(storage.db_path)) as conn:
        old = to_iso(utc_now().replace(year=2020))
        rows = [
            ("a", "x:1", "blocked", "offline_guard", old),  # too old
            ("a", "x:1", "allowed", "user_submitted_url", to_iso(utc_now())),  # not blocked
            ("a", "x:1", "blocked", "self_test", to_iso(utc_now())),  # a self-test probe
            ("a", "x:1", "blocked", "offline_guard", to_iso(utc_now())),
            ("a", "x:1", "blocked", "offline_guard", to_iso(utc_now())),
        ]
        conn.executemany("INSERT INTO network_events (component, destination, action, reason, created_at) VALUES (?,?,?,?,?)", rows)
    assert guard.blocked_last_24h() == 2
    assert OfflineGuard(enabled=True).blocked_last_24h() == 0  # no database


# Self-test ------------------------------------------------------------------------------------------------

def test_self_test_passes_when_everything_is_in_place(guard: OfflineGuard, storage: PathResolver) -> None:
    guard.apply_environment()
    result = guard.self_test()
    assert result.passed, result.summary()
    assert {c.name for c in result.checks} == {
        "model libraries offline", "external host blocked", "loopback allowed", "empty allowlist opens nothing",
        "per-job allowlist opens and closes", "recording works",
    }
    assert guard.last_self_test is result and result.ran_at.endswith("Z")
    assert events(storage) == [], "the self-test must not leave network_events rows behind"
    assert guard.blocked_last_24h() == 0


def test_self_test_fails_when_the_environment_was_not_set(guard: OfflineGuard) -> None:
    result = guard.self_test()  # apply_environment() was never called
    assert not result.passed
    failed = [c for c in result.checks if not c.passed]
    assert [c.name for c in failed] == ["model libraries offline"]
    assert "HF_HUB_OFFLINE=1" in failed[0].detail


def test_self_test_notices_a_guard_that_lets_everything_through(guard: OfflineGuard, monkeypatch: pytest.MonkeyPatch) -> None:
    guard.apply_environment()
    monkeypatch.setattr(OfflineGuard, "_enforce", lambda self, component, request, record=True: None)
    result = guard.self_test()
    assert not result.passed
    assert "external host blocked" in [c.name for c in result.checks if not c.passed]


def test_self_test_of_a_disabled_guard_has_nothing_to_check() -> None:
    result = OfflineGuard(enabled=False).self_test()
    assert result.passed and [c.name for c in result.checks] == ["guard"]


# Process start --------------------------------------------------------------------------------------------

def test_start_guard_reads_the_setting_and_sets_the_environment(settings: Settings, storage: PathResolver) -> None:
    guard = og.start_guard(settings)
    assert guard.enabled and os.environ["HF_HUB_OFFLINE"] == "1"  # default: on
    assert og.current_guard() is guard
    assert guard.self_test().passed


def test_start_guard_honours_a_guard_switched_off_in_settings(settings: Settings, storage: PathResolver) -> None:
    with closing(connect(storage.db_path)) as conn:
        set_values(conn, {"offline_guard_enabled": False})
    guard = og.start_guard(settings)
    assert not guard.enabled and "HF_HUB_OFFLINE" not in os.environ


def test_start_guard_works_before_the_database_exists(settings: Settings) -> None:
    guard = og.start_guard(settings)  # fresh install: no data folder yet, the guard is on by default
    assert guard.enabled and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert not settings.data_root.exists(), "reading the setting must not create anything"


def test_the_shared_client_factory_needs_a_started_guard(storage: PathResolver) -> None:
    with pytest.raises(RuntimeError, match="not been started"):
        og.http_client("qdrant")
    og.install_guard(OfflineGuard(db_path=storage.db_path))
    with og.http_client("qdrant") as client, pytest.raises(NetworkBlockedError):
        client.get("https://example.com")
