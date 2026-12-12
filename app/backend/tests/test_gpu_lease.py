from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.worker.gpu_lease import API_PRIORITY, WORKER_PRIORITY, GpuLease, LeaseError, LeaseLost, LeaseTimeout


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 11, 4, 10, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def make(storage: PathResolver, kind: str, holder: str, clock: FakeClock, **kwargs) -> GpuLease:  # type: ignore[no-untyped-def]
    return GpuLease(storage.db_path, kind=kind, holder_id=holder, clock=clock, **kwargs)  # type: ignore[arg-type]


def row(storage: PathResolver) -> dict:
    conn = connect(storage.db_path)
    try:
        return dict(conn.execute("SELECT * FROM gpu_lease").fetchone())
    finally:
        conn.close()


def test_a_free_lease_is_granted_and_recorded(storage: PathResolver, clock: FakeClock) -> None:
    worker = make(storage, "worker", "worker-1", clock)
    lease = worker.try_grant(worker.request("asr"))
    assert lease is not None
    assert (lease.generation, lease.holder_kind, lease.holder_id, lease.purpose) == (1, "worker", "worker-1", "asr")
    state = row(storage)
    assert (state["holder_kind"], state["holder_id"], state["purpose"], state["generation"]) == ("worker", "worker-1", "asr", 1)
    assert state["expires_at"] == "2026-11-04T10:00:30.000Z"  # 30 s lease
    assert state["acquired_at"] == state["heartbeat_at"] == "2026-11-04T10:00:00.000Z"
    assert worker.state().holder_id == "worker-1" and not worker.state().free


def test_every_grant_adds_one_to_the_generation(storage: PathResolver, clock: FakeClock) -> None:
    worker = make(storage, "worker", "worker-1", clock)
    seen = []
    for _ in range(3):
        lease = worker.try_grant(worker.request("batch"))
        assert lease is not None
        seen.append(lease.generation)
        assert worker.release(lease)
    assert seen == [1, 2, 3]
    assert row(storage)["holder_kind"] is None  # released
    assert row(storage)["generation"] == 3  # the counter never goes back


def test_only_one_holder_at_a_time(storage: PathResolver, clock: FakeClock) -> None:
    worker, api = make(storage, "worker", "w", clock), make(storage, "api", "a", clock)
    assert worker.try_grant(worker.request("asr")) is not None
    assert api.try_grant(api.request("qa_answer")) is None
    assert api.state().holder_id == "w"


def test_requests_are_granted_by_priority_then_by_age(storage: PathResolver, clock: FakeClock) -> None:
    holder = make(storage, "worker", "holder", clock)
    first_worker, second_worker = make(storage, "worker", "w-old", clock), make(storage, "worker", "w-new", clock)
    api = make(storage, "api", "api-1", clock)

    held = holder.try_grant(holder.request("batch"))
    assert held is not None
    old_request = first_worker.request("ocr")
    clock.advance(1)
    new_request = second_worker.request("ocr")
    clock.advance(1)
    api_request = api.request("qa_answer")  # asked last, but priority 200 beats 100

    holder.release(held)
    assert first_worker.try_grant(old_request) is None  # the answer is first in line
    assert second_worker.try_grant(new_request) is None
    answer = api.try_grant(api_request)
    assert answer is not None and answer.generation == 2
    assert first_worker.try_grant(old_request) is None  # still held by the answer

    api.release(answer)
    assert second_worker.try_grant(new_request) is None  # the older worker request goes first
    older = first_worker.try_grant(old_request)
    assert older is not None and older.holder_id == "w-old"
    first_worker.release(older)
    newer = second_worker.try_grant(new_request)
    assert newer is not None and newer.holder_id == "w-new"


def test_same_priority_is_first_come_first_served_even_within_one_millisecond(storage: PathResolver, clock: FakeClock) -> None:
    a, b = make(storage, "worker", "a", clock), make(storage, "worker", "b", clock)
    ra, rb = a.request("x"), b.request("x")  # the clock did not move: same requested_at
    assert b.try_grant(rb) is None  # a asked first
    assert a.try_grant(ra) is not None


def test_a_custom_priority_is_honoured(storage: PathResolver, clock: FakeClock) -> None:
    worker = make(storage, "worker", "w", clock)
    urgent = worker.request("urgent", priority=500)
    plain = worker.request("plain")
    assert worker.try_grant(plain) is None
    assert worker.try_grant(urgent) is not None


def test_an_expired_lease_can_be_taken_over(storage: PathResolver, clock: FakeClock) -> None:
    crashed, other = make(storage, "worker", "crashed", clock), make(storage, "api", "api", clock)
    old = crashed.try_grant(crashed.request("asr"))
    assert old is not None
    request = other.request("qa_answer")
    clock.advance(29)
    assert other.try_grant(request) is None  # still inside its 30 s
    clock.advance(2)
    new = other.try_grant(request)
    assert new is not None and new.holder_id == "api" and new.generation == old.generation + 1


def test_a_stale_generation_is_rejected(storage: PathResolver, clock: FakeClock) -> None:
    crashed, other = make(storage, "worker", "crashed", clock), make(storage, "api", "api", clock)
    old = crashed.try_grant(crashed.request("asr"))
    assert old is not None
    clock.advance(31)
    new = other.try_grant(other.request("qa_answer"))
    assert new is not None

    with pytest.raises(LeaseLost):
        crashed.verify(old)  # fencing: the old holder must stop
    with pytest.raises(LeaseLost):
        crashed.renew(old)
    assert not crashed.is_held(old)
    assert crashed.release(old) is False  # and cannot free the lease that now belongs to someone else
    assert other.is_held(new)
    assert row(storage)["holder_id"] == "api"


def test_renewing_keeps_the_lease_alive(storage: PathResolver, clock: FakeClock) -> None:
    worker, api = make(storage, "worker", "w", clock), make(storage, "api", "a", clock)
    lease = worker.try_grant(worker.request("asr"))
    assert lease is not None
    for _ in range(4):
        clock.advance(20)
        lease = worker.renew(lease)  # each renewal is 30 s from now
        assert api.try_grant(api.request("x")) is None or pytest.fail("granted while held")
    assert lease.expires_at == "2026-11-04T10:01:50.000Z"
    assert worker.is_held(lease)
    assert row(storage)["heartbeat_at"] == "2026-11-04T10:01:20.000Z"


def test_a_lease_that_ran_out_cannot_be_renewed(storage: PathResolver, clock: FakeClock) -> None:
    worker = make(storage, "worker", "w", clock)
    lease = worker.try_grant(worker.request("asr"))
    assert lease is not None
    clock.advance(31)
    with pytest.raises(LeaseLost, match="expired"):
        worker.renew(lease)  # even though nobody took it over, a holder that missed its renewal re-requests


def test_release_with_the_wrong_holder_changes_nothing(storage: PathResolver, clock: FakeClock) -> None:
    worker = make(storage, "worker", "w", clock)
    lease = worker.try_grant(worker.request("asr"))
    assert lease is not None
    impostor = type(lease)(lease.holder_kind, "someone-else", lease.purpose, lease.generation, lease.expires_at, lease.request_id)
    assert worker.release(impostor) is False
    assert worker.is_held(lease)


def test_the_worker_sees_a_higher_priority_request_waiting(storage: PathResolver, clock: FakeClock) -> None:
    worker, api = make(storage, "worker", "w", clock), make(storage, "api", "a", clock)
    lease = worker.try_grant(worker.request("asr"))
    assert lease is not None
    assert not worker.higher_priority_waiting()  # batch boundary: nobody is waiting
    other_worker = make(storage, "worker", "w2", clock)
    other_worker.request("ocr")
    assert not worker.higher_priority_waiting()  # an equal-priority request does not preempt
    request = api.request("qa_answer")
    assert worker.higher_priority_waiting()  # an answer is waiting: release now
    assert worker.state().waiting == 2
    api.abandon(request)
    assert not worker.higher_priority_waiting()
    assert not api.higher_priority_waiting()  # nothing outranks an answer


def test_an_abandoned_request_does_not_block_the_queue(storage: PathResolver, clock: FakeClock) -> None:
    worker, api = make(storage, "worker", "w", clock), make(storage, "api", "a", clock)
    request = api.request("qa_answer")
    wait = worker.request("asr")
    assert worker.try_grant(wait) is None
    api.abandon(request)
    assert worker.try_grant(wait) is not None


def test_a_request_from_a_dead_requester_is_dropped(storage: PathResolver, clock: FakeClock) -> None:
    worker, api = make(storage, "worker", "w", clock), make(storage, "api", "a", clock)
    api.request("qa_answer")  # the API process died right after asking
    wait = worker.request("asr")
    assert worker.try_grant(wait) is None
    clock.advance(95)  # an API request never waits more than 45 s
    assert worker.try_grant(wait) is not None


def test_acquire_times_out_and_leaves_the_queue(storage: PathResolver, clock: FakeClock) -> None:
    holder, api = make(storage, "worker", "w", clock), make(storage, "api", "a", clock)
    assert holder.try_grant(holder.request("asr")) is not None
    waited = []
    started = time.monotonic()
    with pytest.raises(LeaseTimeout, match="qa_answer"):
        api.acquire("qa_answer", timeout_s=0.3, poll_s=0.05, on_waiting=lambda: waited.append(1))
    assert 0.25 <= time.monotonic() - started < 3
    assert waited == [1]  # announced once
    assert api.state().waiting == 0  # its request was abandoned
    assert not holder.higher_priority_waiting()


def test_acquire_returns_as_soon_as_the_lease_is_free(storage: PathResolver, clock: FakeClock) -> None:
    holder, api = make(storage, "worker", "w", clock), make(storage, "api", "a", clock)
    lease = holder.try_grant(holder.request("asr"))
    assert lease is not None
    threading.Timer(0.2, holder.release, args=(lease,)).start()
    got = api.acquire("qa_answer", timeout_s=5, poll_s=0.02)
    assert got.holder_id == "a"
    assert got.generation == 2


def test_reap_expired_makes_the_lease_read_as_free(storage: PathResolver, clock: FakeClock) -> None:
    worker = make(storage, "worker", "w", clock)
    assert worker.try_grant(worker.request("asr")) is not None
    assert worker.reap_expired() is False  # still valid
    clock.advance(31)
    assert worker.state().free  # expired counts as free even before the row is cleared
    assert row(storage)["holder_kind"] == "worker"
    assert worker.reap_expired() is True
    assert row(storage)["holder_kind"] is None and row(storage)["generation"] == 1


def test_asking_for_an_unknown_or_abandoned_request_is_an_error(storage: PathResolver, clock: FakeClock) -> None:
    worker = make(storage, "worker", "w", clock)
    with pytest.raises(LeaseError, match="Unknown"):
        worker.try_grant("no-such-request")
    request = worker.request("asr")
    worker.abandon(request)
    with pytest.raises(LeaseError, match="abandoned"):
        worker.try_grant(request)


def test_asking_twice_hands_back_the_same_lease(storage: PathResolver, clock: FakeClock) -> None:
    worker = make(storage, "worker", "w", clock)
    request = worker.request("asr")
    first = worker.try_grant(request)
    assert first is not None and worker.try_grant(request) == first


def test_default_priorities_follow_the_spec(storage: PathResolver, clock: FakeClock) -> None:
    assert (WORKER_PRIORITY, API_PRIORITY) == (100, 200)
    assert make(storage, "worker", "w", clock).default_priority == 100
    assert make(storage, "api", "a", clock).default_priority == 200


def test_hold_renews_in_the_background_and_releases(storage: PathResolver) -> None:
    worker = GpuLease(storage.db_path, kind="worker", holder_id="w", ttl_s=0.6)
    with worker.hold("asr", timeout_s=2) as held:
        first_expiry = held.lease.expires_at
        time.sleep(1.0)  # longer than the lease itself: only the renewer thread keeps it alive
        held.check()
        assert held.lease.expires_at > first_expiry
        assert not held.lost
    assert worker.state().free


def test_hold_notices_when_it_is_fenced_out(storage: PathResolver) -> None:
    worker = GpuLease(storage.db_path, kind="worker", holder_id="w", ttl_s=0.6)
    with worker.hold("asr", timeout_s=2) as held:
        conn = connect(storage.db_path)
        conn.execute("UPDATE gpu_lease SET holder_id = 'thief', generation = generation + 1")  # taken over
        conn.close()
        deadline = time.monotonic() + 3
        while not held.lost and time.monotonic() < deadline:
            time.sleep(0.05)
        assert held.lost
        with pytest.raises(LeaseLost):
            held.check()
    assert row(storage)["holder_id"] == "thief"  # releasing the stale lease did not free the thief's


def test_many_threads_never_hold_the_lease_together(storage: PathResolver) -> None:
    """The grant is one write transaction, so even a crowd polling at once gets mutual exclusion."""
    inside = 0
    peak = 0
    guard = threading.Lock()
    done = 0

    def run(index: int) -> None:
        nonlocal inside, peak, done
        client = GpuLease(storage.db_path, kind="api" if index % 3 == 0 else "worker", holder_id=f"h{index}", ttl_s=10)
        for _ in range(4):
            lease = client.acquire("batch", timeout_s=30, poll_s=0.005)
            with guard:
                inside += 1
                peak = max(peak, inside)
            time.sleep(0.002)
            with guard:
                inside -= 1
            assert client.release(lease)
        with guard:
            done += 1

    threads = [threading.Thread(target=run, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert done == 8
    assert peak == 1
    assert row(storage)["generation"] == 8 * 4  # one increment per grant, none lost


def test_the_lease_survives_a_busy_database(storage: PathResolver, monkeypatch: pytest.MonkeyPatch) -> None:
    """ARCH-03 (ADR-0016): two renewals in a row that find the database busy must not lose the lease. A busy renewal is
    tried again within a second, not a whole tick later (two whole ticks would pass the lease's lifetime)."""
    import sqlite3

    # A 6 s lease ticks every 2 s. Two busy ticks would be at 2 s and 4 s and the next try at 6 s, when the lease has run
    # out; with the quick retry the tries are at 2 s, 3 s (both busy) and 4 s, well inside the lease.
    worker = GpuLease(storage.db_path, kind="worker", holder_id="w", ttl_s=6.0)
    real_renew = GpuLease.renew
    busy = {"left": 2}

    def renew(self: GpuLease, lease):  # type: ignore[no-untyped-def]
        if busy["left"]:
            busy["left"] -= 1
            raise sqlite3.OperationalError("database is locked")
        return real_renew(self, lease)

    monkeypatch.setattr(GpuLease, "renew", renew)
    with worker.hold("asr", timeout_s=2) as held:
        first_expiry = held.lease.expires_at
        time.sleep(4.6)  # after the third try
        assert busy["left"] == 0
        assert not held.lost
        held.check()
        assert held.lease.expires_at > first_expiry
    assert worker.state().free
