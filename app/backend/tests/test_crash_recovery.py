"""Kill the worker process in the middle of a stage; a new worker resumes the job at that stage (WF-06 section 2)."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from wele.config import Settings, load_settings
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.worker.runner import Worker
from wele.worker.stages import INGEST_STAGES, StageContext, StageRegistry

VICTIM = """
import sys, time
from pathlib import Path
from wele.config import load_settings
from wele.storage.paths import PathResolver
from wele.worker.runner import Worker
from wele.worker.stages import INGEST_STAGES, StageRegistry

settings = load_settings(env_file=None, data_root=Path(sys.argv[1]), job_heartbeat_s=1, job_lease_ttl_s=2, worker_poll_interval_s=0.05)
registry = StageRegistry()

def hang(ctx):
    print("IN_" + ctx.stage, flush=True)
    time.sleep(600)

for name in INGEST_STAGES:
    registry.register(name, hang if name == "asr" else (lambda ctx: None))
Worker(settings, PathResolver.from_settings(settings), registry=registry, worker_id="victim", sampler=None).poll_once()
"""


def test_a_killed_worker_is_replaced_and_the_job_resumes_at_the_stage_it_died_in(
    settings: Settings, storage: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    video_id = make_video()
    job_id = make_job("ingest", video_id)
    process = subprocess.Popen([sys.executable, "-c", VICTIM, str(settings.data_root)], stdout=subprocess.PIPE, text=True)
    try:
        marker: list[str] = []
        reader = threading.Thread(target=lambda: marker.append(process.stdout.readline().strip()), daemon=True)  # type: ignore[union-attr]
        reader.start()
        reader.join(timeout=60)
        assert marker == ["IN_asr"], f"the victim never reached asr: {marker}"
        process.kill()  # no cleanup, no goodbye: a crash
        process.wait(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()

    with closing(connect(storage.db_path)) as conn:
        job = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        assert job["status"] == "running" and job["lease_owner"] == "victim" and job["current_stage"] == "asr"
        done = {r["stage"]: r["status"] for r in conn.execute("SELECT stage, status FROM job_stages WHERE job_id = ?", (job_id,))}
    assert done["probe"] == "succeeded" and done["vad_lid"] == "succeeded" and done["asr"] == "running"

    time.sleep(2.5)  # the lease (2 s) runs out because nobody renews it
    ran: list[str] = []
    registry = StageRegistry()
    for name in INGEST_STAGES:
        registry.register(name, lambda ctx, name=name: ran.append(ctx.stage))
    fresh = load_settings(env_file=None, data_root=settings.data_root, job_heartbeat_s=1, job_lease_ttl_s=30, worker_poll_interval_s=0.05)
    replacement = Worker(fresh, storage, registry=registry, worker_id="replacement", sampler=None)
    report = replacement.startup()
    assert report.jobs_requeued == 1
    assert replacement.poll_once() is True

    assert ran == list(INGEST_STAGES[INGEST_STAGES.index("asr"):])  # resumes at asr; the finished stages are not repeated
    with closing(connect(storage.db_path)) as conn:
        job = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        assert job["status"] == "succeeded" and job["attempt"] == 1
        events = [r["event_type"] for r in conn.execute("SELECT event_type FROM job_events WHERE job_id = ?", (job_id,))]
    assert "retry_scheduled" in events
    assert isinstance(StageContext, type) and Path(settings.data_root).exists()
