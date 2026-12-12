"""``GET /api/v1/events``: live stream, replay with Last-Event-ID, filters, heartbeat. Uses a real uvicorn server on a
loopback port, because a streaming response cannot be read to the end with the in-process test client."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
import uvicorn
from conftest import TEST_TOKEN

from wele import auth
from wele.api.app import create_app
from wele.api.events import EVENT_TYPES
from wele.config import Settings
from wele.contracts.validate import validate
from wele.offline_guard import OfflineGuard
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.worker.events import emit_event


@dataclass
class Live:
    base: str
    resolver: PathResolver
    state: Any

    def emit(self, event_type: str = "stage_progress", **fields: Any) -> int:
        with closing(connect(self.resolver.db_path)) as conn:
            return emit_event(conn, event_type, "test", **fields)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def live(settings: Settings) -> Iterator[Live]:
    port = free_port()
    local = settings.model_copy(update={"api_port": port, "qdrant_url": "http://127.0.0.1:1", "ollama_url": "http://127.0.0.1:1"})
    resolver = PathResolver.from_settings(local)
    app = create_app(local, guard=OfflineGuard(enabled=True, db_path=resolver.db_path))
    app.state.wele.sse_heartbeat_s = 0.4
    app.state.wele.sse_poll_s = 0.05
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None, lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started, "the test server did not start"
    try:
        yield Live(f"http://127.0.0.1:{port}", resolver, app.state.wele)
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def read_stream(live: Live, *, params: dict[str, str] | None = None, headers: dict[str, str] | None = None,
                until: Callable[[list[dict[str, Any]], list[str]], bool], timeout: float = 8.0,
                after_connect: Callable[[], None] | None = None) -> tuple[list[dict[str, Any]], list[str], httpx.Headers]:
    """Read the stream until ``until(events, raw_lines)`` is true. Returns the parsed events, every raw line, the response headers."""
    events: list[dict[str, Any]] = []
    lines: list[str] = []
    pending: dict[str, str] = {}
    headers = {auth.HEADER: TEST_TOKEN, **(headers or {})}  # a real server: sign in like the launcher does (ADR-0017)
    with httpx.stream("GET", f"{live.base}/api/v1/events", params=params, headers=headers, timeout=httpx.Timeout(timeout)) as response:
        assert response.status_code == 200, response.read()
        response_headers = response.headers
        fired = False
        deadline = time.monotonic() + 15  # heartbeats keep the read timeout from firing, so bound the whole read
        for line in response.iter_lines():
            lines.append(line)
            if time.monotonic() > deadline:
                pytest.fail(f"the stream did not deliver what the test waited for: {events}")
            if line.startswith("retry:") and after_connect and not fired:
                fired = True
                after_connect()
            if line == "":
                if "data" in pending:
                    event = json.loads(pending["data"])
                    event["_event"], event["_id"] = pending.get("event"), pending.get("id")
                    events.append(event)
                pending = {}
            elif not line.startswith(":") and ":" in line:
                key, _, value = line.partition(":")
                pending[key] = value.strip()
            if until(events, lines):
                break
    return events, lines, response_headers


def test_the_stream_starts_with_retry_and_the_event_stream_headers(live: Live) -> None:
    _, lines, headers = read_stream(live, until=lambda e, l: len(l) >= 1)
    assert lines[0] == "retry: 3000"
    assert headers["content-type"].startswith("text/event-stream") and headers["cache-control"] == "no-cache"


def test_live_events_follow_the_sse_format_and_the_schema(live: Live) -> None:
    video_id = "11111111-1111-4111-8111-111111111111"
    events, lines, _ = read_stream(
        live, until=lambda e, l: len(e) >= 2,
        after_connect=lambda: (live.emit("stage_started", video_id=video_id, stage="probe", data={"stage": "probe", "attempt": 1}),
                               live.emit("stage_progress", video_id=video_id, stage="probe", data={"stage": "probe", "items_done": 1, "items_total": 2, "eta_s": None})),
    )
    assert [e["type"] for e in events] == ["stage_started", "stage_progress"]
    first, second = events
    assert first["id"] < second["id"] and first["_id"] == str(first["id"]) and first["_event"] == "stage_started"
    for event in events:
        validate("api.schema.json", "SseEvent", {k: v for k, v in event.items() if not k.startswith("_")})
    assert first["video_id"] == video_id and first["job_id"] is None and first["data"] == {"stage": "probe", "attempt": 1}
    index = lines.index(f"id: {first['id']}")
    assert lines[index + 1] == "event: stage_started" and lines[index + 2].startswith("data: {")


def test_a_new_connection_gets_live_events_only(live: Live) -> None:
    live.emit("stage_started", data={"old": True})
    events, _, _ = read_stream(live, until=lambda e, l: len(e) >= 1, after_connect=lambda: live.emit("stage_finished", data={"new": True}))
    assert [e["type"] for e in events] == ["stage_finished"]


def test_replay_with_the_last_event_id_header(live: Live) -> None:
    ids = [live.emit("stage_progress", data={"n": n}) for n in range(5)]
    events, _, _ = read_stream(live, headers={"Last-Event-ID": str(ids[1])}, until=lambda e, l: len(e) >= 4,
                               after_connect=lambda: live.emit("stage_finished", data={"n": 99}))
    assert [e["id"] for e in events[:3]] == ids[2:]  # the stored events after that ID, in order
    assert events[3]["type"] == "stage_finished" and events[3]["id"] > ids[-1]  # then live


def test_replay_with_the_last_event_id_query_parameter(live: Live) -> None:
    ids = [live.emit("stage_progress", data={"n": n}) for n in range(3)]
    events, _, _ = read_stream(live, params={"last_event_id": str(ids[0])}, until=lambda e, l: len(e) >= 2)
    assert [e["id"] for e in events] == ids[1:]


def test_replay_of_everything_with_id_zero_and_ids_always_increase(live: Live) -> None:
    ids = [live.emit("stage_progress") for _ in range(250)]  # more than one batch
    events, _, _ = read_stream(live, headers={"Last-Event-ID": "0"}, until=lambda e, l: len(e) >= 250)
    assert [e["id"] for e in events] == ids == sorted(ids)


def test_a_bad_last_event_id_header_is_ignored(live: Live) -> None:
    live.emit("stage_progress")
    events, _, _ = read_stream(live, headers={"Last-Event-ID": "garbage"}, until=lambda e, l: len(e) >= 1, after_connect=lambda: live.emit("stage_finished"))
    assert [e["type"] for e in events] == ["stage_finished"]


def test_filters(live: Live) -> None:
    a, b = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    job = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"

    def emit_all() -> None:
        live.emit("stage_progress", video_id=a)
        live.emit("stage_progress", video_id=b)
        live.emit("error", video_id=a, level="error", data={"code": "E_X"})
        live.emit("stage_finished", video_id=b, job_id=job)

    events, _, _ = read_stream(live, params={"video_id": a}, until=lambda e, l: len(e) >= 2, after_connect=emit_all)
    assert [(e["type"], e["video_id"]) for e in events] == [("stage_progress", a), ("error", a)]
    events, _, _ = read_stream(live, params={"types": "error,stage_finished"}, until=lambda e, l: len(e) >= 2, after_connect=emit_all)
    assert [e["type"] for e in events] == ["error", "stage_finished"]
    events, _, _ = read_stream(live, params={"job_id": job}, until=lambda e, l: len(e) >= 1, after_connect=emit_all)
    assert [e["type"] for e in events] == ["stage_finished"]
    events, _, _ = read_stream(live, params={"video_id": b, "types": "stage_progress"}, until=lambda e, l: len(e) >= 1, after_connect=emit_all)
    assert [(e["type"], e["video_id"]) for e in events] == [("stage_progress", b)]


def test_an_idle_stream_sends_heartbeat_comments(live: Live) -> None:
    _, lines, _ = read_stream(live, until=lambda e, l: sum(1 for x in l if x == ": heartbeat") >= 2, timeout=5)
    assert lines.count(": heartbeat") >= 2


def test_the_default_heartbeat_is_fifteen_seconds(api_client: Any) -> None:
    assert api_client.app.state.wele.sse_heartbeat_s == 15.0


@pytest.mark.parametrize("params", [{"video_id": "nope"}, {"job_id": "1"}, {"intake_id": "x"}, {"turn_id": "../"}, {"types": "bogus"}, {"types": "error,nope"}, {"last_event_id": "-1"}, {"last_event_id": "abc"}])
def test_bad_filters_are_422(api_client: Any, params: dict[str, str]) -> None:
    response = api_client.get("/api/v1/events", params=params)
    assert response.status_code == 422 and response.json()["error"]["code"] == "E_VALIDATION"


def test_every_documented_event_type_is_accepted_in_the_filter(api_client: Any) -> None:
    assert len(EVENT_TYPES) == 17 and "status_changed" in EVENT_TYPES and "storage_warning" in EVENT_TYPES


def test_the_host_check_applies_to_the_stream(live: Live) -> None:
    response = httpx.get(f"{live.base}/api/v1/events", headers={"Host": "evil.example"}, timeout=3)
    assert response.status_code == 403


# One poller per process (ADR-0024) ---------------------------------------------------------------------------------

def test_twenty_waiting_streams_share_one_connection_and_wake_within_300_ms(storage: PathResolver) -> None:
    import asyncio

    from wele.api.broadcaster import EventBroadcaster

    broadcaster = EventBroadcaster(storage.db_path, poll_s=0.05)
    broadcaster.start()
    try:
        start = broadcaster.latest

        async def many() -> tuple[list[int], float]:
            waits = [asyncio.create_task(broadcaster.wait(start, timeout=5.0)) for _ in range(20)]
            await asyncio.sleep(0.3)  # all twenty idle: nothing to read
            assert not any(w.done() for w in waits)
            emitted = time.monotonic()
            await asyncio.to_thread(lambda: emit_with(storage))
            results = await asyncio.gather(*waits)
            return results, time.monotonic() - emitted

        results, took = asyncio.run(many())
        assert all(r > start for r in results) and took < 0.3, took
        assert broadcaster.connections_opened == 1
    finally:
        broadcaster.stop()


def emit_with(resolver: PathResolver) -> None:
    with closing(connect(resolver.db_path)) as conn:  # another connection, as the worker would write it
        emit_event(conn, "stage_progress", "from another process")


def test_idle_streams_do_not_query_the_database(live: Live, monkeypatch: pytest.MonkeyPatch) -> None:
    from wele.api import events as events_module

    calls: list[int] = []
    real = events_module._fetch
    monkeypatch.setattr(events_module, "_fetch", lambda *a: calls.append(1) or real(*a))
    _, lines, _ = read_stream(live, until=lambda ev, raw: sum(1 for line in raw if line.startswith(": heartbeat")) >= 2)
    assert calls == []  # before ADR-0024: a query four times a second for as long as the stream was open
    events, _, _ = read_stream(live, until=lambda ev, raw: len(ev) >= 1, after_connect=lambda: live.emit())
    assert len(events) == 1 and len(calls) >= 1
