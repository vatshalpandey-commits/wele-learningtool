"""Progress and time estimates (WF-06 section 5, I8).

* Stage progress is ``items_done / items_total``.
* Video progress is a weighted sum over the four user-facing stages: Extracting 15 %, Transcribing 25 %,
  Analyzing Frames 45 %, Indexing 15 %. Chapter generation runs after the video is Ready and is not part of it.
* The time left for a stage is the remaining items times the average time per item on this machine (a moving
  average over the last 10 runs). Until there is history, the WF-01 planning estimates are used.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from typing import NamedTuple

from wele.worker.stages import INGEST_STAGES, pipeline_for

PHASE_OF_STAGE: dict[str, str] = {
    "probe": "extracting", "playback_proxy": "extracting", "audio_extract": "extracting", "frame_candidates": "extracting",
    "frame_gating": "extracting", "vad_lid": "transcribing", "asr": "transcribing", "ocr": "analyzing_frames",
    "visual_description": "analyzing_frames", "pivot_translation": "indexing", "chunking": "indexing",
    "embedding": "indexing", "vector_upsert": "indexing",
}
PHASES = ("extracting", "transcribing", "analyzing_frames", "indexing")
WEIGHTS = {"extracting": 0.15, "transcribing": 0.25, "analyzing_frames": 0.45, "indexing": 0.15}
# WF-01 section 8, the middle of each range, as seconds of work per second of video.
PLANNING_RATIO = {"extracting": 5.5 * 60 / 3600, "transcribing": 7 * 60 / 3600, "analyzing_frames": 15 * 60 / 3600,
                  "indexing": 3.5 * 60 / 3600}
HISTORY_RUNS = 10


class StageState(NamedTuple):
    status: str  # pending | running | succeeded | failed | skipped
    items_done: int | None = None
    items_total: int | None = None
    elapsed_s: float = 0.0


def stage_fraction(state: StageState | None) -> float:
    if state is None or state.status in ("pending", "failed"):
        return 0.0
    if state.status in ("succeeded", "skipped"):
        return 1.0
    if state.items_total:
        return max(0.0, min(1.0, (state.items_done or 0) / state.items_total))
    return 0.0


def job_progress(job_type: str, from_stage: str | None, states: Mapping[str, StageState]) -> float:
    """0..1. Stages before ``from_stage`` were finished by an earlier run and count as done."""
    if job_type in ("ingest", "rerun_stage"):
        skipped_before = set(INGEST_STAGES) - set(pipeline_for(job_type, from_stage))
        total = 0.0
        for phase in PHASES:
            stages = [s for s in INGEST_STAGES if PHASE_OF_STAGE.get(s) == phase]
            fractions = [1.0 if s in skipped_before else stage_fraction(states.get(s)) for s in stages]
            total += WEIGHTS[phase] * sum(fractions) / len(fractions)
        return round(total, 4)
    stages = pipeline_for(job_type, from_stage)
    if not stages:
        return 0.0
    return round(sum(stage_fraction(states.get(s)) for s in stages) / len(stages), 4)


def video_status_for(stage: str) -> str | None:
    """The user-facing video status while ``stage`` runs (None for stages after Ready, like chaptering)."""
    return PHASE_OF_STAGE.get(stage)


def _history(conn: sqlite3.Connection, stage: str) -> tuple[float | None, float | None]:
    """(average ms per item, average duration ms) over the last runs of ``stage`` on this machine."""
    rows = conn.execute(
        "SELECT duration_ms, items_total FROM job_stages WHERE stage = ? AND status = 'succeeded' AND duration_ms > 0"
        " ORDER BY finished_at DESC LIMIT ?", (stage, HISTORY_RUNS)).fetchall()
    if not rows:
        return None, None
    per_item = [r["duration_ms"] / r["items_total"] for r in rows if r["items_total"]]
    return (sum(per_item) / len(per_item) if per_item else None), sum(r["duration_ms"] for r in rows) / len(rows)


def eta_seconds(conn: sqlite3.Connection, job_type: str, from_stage: str | None, states: Mapping[str, StageState],
                video_duration_s: float | None) -> float | None:
    """Time left for the job, or None when there is neither history nor a video duration to plan from."""
    stages = pipeline_for(job_type, from_stage)
    if job_type in ("ingest", "rerun_stage"):
        stages = [s for s in stages if s in PHASE_OF_STAGE]  # chaptering comes after Ready
    remaining, known = 0.0, False
    for stage in stages:
        state = states.get(stage)
        fraction = stage_fraction(state)
        if fraction >= 1.0:
            continue
        per_item, duration = _history(conn, stage)
        if per_item is not None and state and state.items_total:
            remaining += (state.items_total - (state.items_done or 0)) * per_item / 1000
            known = True
        elif duration is not None:
            remaining += max(duration / 1000 * (1 - fraction) - 0.0, 0.0)
            known = True
        elif video_duration_s and stage in PHASE_OF_STAGE:
            phase = PHASE_OF_STAGE[stage]
            share = sum(1 for s in INGEST_STAGES if PHASE_OF_STAGE.get(s) == phase)
            remaining += PLANNING_RATIO[phase] * video_duration_s / share * (1 - fraction)
            known = True
    return round(remaining, 1) if known else None
