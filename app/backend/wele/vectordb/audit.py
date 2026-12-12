"""The AC-10 audit (VECTOR_RECORD_SCHEMA "Validation"): ``wele audit``.

Every point of the collection is checked against ``vector_record.schema.json`` and the seven rules:

1. mandatory fields and types, and the ``dense_orig`` vector (the schema; ``_en`` vectors unless the pivot failed);
2. ``0 <= start_timestamp <= end_timestamp <= duration + 0.5``;
3. each ``_hms`` field is its float, floored and formatted;
4. ``language`` is ``mixed`` exactly when ``languages`` has two or more entries;
5. ``source_reference``, ``video_ref`` and ``frame_ref`` are logical paths of files that exist;
6. visual and OCR records carry ``frame_id`` and ``frame_ref``; transcript records a non-empty ``segment_refs``;
7. the point ID equals ``payload.record_id``.

Then the counts: for each video, the points in Qdrant, the current ``records`` artifact and ``videos.record_count``
must agree. The chunking stage runs the payload rules too, before it writes a record (I6).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any

from wele.contracts.validate import violations
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect
from wele.storage.paths import PathResolver

DURATION_SLACK_S = 0.5


def hms(seconds: float) -> str:
    total = int(math.floor(max(0.0, float(seconds)) + 1e-9))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _exists(resolver: PathResolver | None, logical: str) -> bool:
    if resolver is None:
        return True
    try:
        if resolver.physical(logical).is_file():
            return True
    except Exception:
        return False
    return _archived_original(resolver, logical) or _remakeable_playback(resolver, logical)


_ORIGINAL = re.compile(r"local-storage/videos/([0-9a-f-]{36})/source\.[a-z0-9]+")
_PLAYBACK = re.compile(r"local-storage/videos/([0-9a-f-]{36})/playback\.mp4")


def _remakeable_playback(resolver: PathResolver, logical: str) -> bool:
    """A remux playback copy deleted to free space (I12, ``delete_remux_copies``) counts as present while its original
    is there: the player re-makes it from the original in seconds on the next play."""
    found = _PLAYBACK.fullmatch(logical)
    if found is None:
        return False
    try:
        with closing(connect(resolver.db_path)) as conn:
            row = conn.execute("SELECT playback_strategy, original_path FROM videos WHERE video_id = ? AND playback_path = ?",
                               (found.group(1), logical)).fetchone()
    except Exception:
        return False
    if row is None or row["playback_strategy"] != "remux" or not row["original_path"]:
        return False
    try:
        return resolver.physical(row["original_path"]).is_file() or _archived_original(resolver, row["original_path"])
    except Exception:
        return False


def _archived_original(resolver: PathResolver, logical: str) -> bool:
    """An original moved to the archive folder (I12) counts as present: its copy was verified when it was moved, and an
    unplugged drive must not make the records of a Ready video look broken."""
    found = _ORIGINAL.fullmatch(logical)
    if found is None:
        return False
    try:
        with closing(connect(resolver.db_path)) as conn:
            row = conn.execute("SELECT original_location FROM videos WHERE video_id = ? AND original_path = ?", (found.group(1), logical)).fetchone()
    except Exception:
        return False
    return row is not None and row["original_location"] == "archive"


def payload_problems(payload: dict[str, Any], duration: float | None, resolver: PathResolver | None) -> list[str]:
    """Rules 1-6 for one payload (``resolver=None`` skips the file checks)."""
    problems = [f"schema: {'.'.join(map(str, v.path)) or '/'}: {v.message}" for v in violations("vector_record.schema.json", "payload", payload)]
    if problems:
        return problems
    start, end = float(payload["start_timestamp"]), float(payload["end_timestamp"])
    if not 0 <= start <= end:
        problems.append(f"timestamps: start {start} and end {end} are out of order")
    if duration is not None and end > duration + DURATION_SLACK_S:
        problems.append(f"timestamps: end {end} is past the video's duration {duration} + {DURATION_SLACK_S}")
    if payload["start_timestamp_hms"] != hms(start):
        problems.append(f"start_timestamp_hms {payload['start_timestamp_hms']} is not {hms(start)}")
    if payload["end_timestamp_hms"] != hms(end):
        problems.append(f"end_timestamp_hms {payload['end_timestamp_hms']} is not {hms(end)}")
    if (payload["language"] == "mixed") != (len(payload["languages"]) >= 2):
        problems.append(f"language {payload['language']} does not fit languages {payload['languages']}")
    for name in ("source_reference", "video_ref", "frame_ref"):
        if name in payload and not _exists(resolver, payload[name]):
            problems.append(f"{name} {payload[name]} does not exist")
    if payload["content_type"] in ("visual_description", "ocr_text") and not (payload.get("frame_id") and payload.get("frame_ref")):
        problems.append("a visual or OCR record needs frame_id and frame_ref")
    if payload["content_type"] == "audio_transcript" and not payload.get("segment_refs"):
        problems.append("a transcript record needs segment_refs")
    return problems


def point_problems(point: dict[str, Any], duration: float | None, resolver: PathResolver | None) -> list[str]:
    """All seven rules for one Qdrant point (``{"id", "vector", "payload"}``)."""
    payload: dict[str, Any] = point.get("payload") or {}
    shaped: dict[str, Any] = {"id": str(point.get("id")), "vector": point.get("vector") or {}, "payload": payload}
    problems = [f"schema: {'.'.join(map(str, v.path)) or '/'}: {v.message}" for v in violations("vector_record.schema.json", None, shaped)]
    if "dense_orig" not in shaped["vector"]:
        problems.append("the dense_orig vector is missing")
    if shaped["payload"]:
        problems += [p for p in payload_problems(payload, duration, resolver) if not p.startswith("schema:")]
        if shaped["id"] != shaped["payload"].get("record_id"):
            problems.append(f"point ID {shaped['id']} is not payload.record_id {shaped['payload'].get('record_id')}")
    return list(dict.fromkeys(problems))


@dataclass
class VideoAudit:
    video_id: str
    title: str
    status: str
    points: int = 0
    records: int | None = None  # in the current records artifact
    record_count: int = 0  # videos.record_count
    bad_points: int = 0

    @property
    def counts_ok(self) -> bool:
        if self.status != "ready":
            return True  # only Ready videos must be fully indexed
        return self.records is not None and self.points == self.records == self.record_count


@dataclass
class AuditReport:
    collection: str
    points: int = 0
    bad_points: int = 0
    problems: list[tuple[str, str]] = field(default_factory=list)  # (point id, problem), first ones only
    videos: list[VideoAudit] = field(default_factory=list)
    orphans: int = 0  # points of videos that are not in the library

    @property
    def passed(self) -> bool:
        return self.bad_points == 0 and self.orphans == 0 and all(v.counts_ok for v in self.videos)

    def lines(self) -> list[str]:
        out = [f"Collection {self.collection}: {self.points} points, {self.bad_points} failing the schema audit (AC-10)"]
        for point_id, problem in self.problems:
            out.append(f"  point {point_id}: {problem}")
        for v in self.videos:
            mark = "ok" if v.counts_ok else "MISMATCH"
            out.append(f"  {mark:8} {v.video_id} [{v.status}] points {v.points}, records {v.records}, "
                       f"record_count {v.record_count}  {v.title}")
        if self.orphans:
            out.append(f"  {self.orphans} points belong to videos that are not in the library")
        out.append("PASSED" if self.passed else "FAILED")
        return out


def run_audit(points: Iterable[dict[str, Any]], resolver: PathResolver, collection: str, *, max_problems: int = 50,
              on_point: Callable[[int], None] | None = None) -> AuditReport:
    store = ArtifactStore(resolver)
    with closing(connect(resolver.db_path)) as conn:
        videos = {r["video_id"]: r for r in conn.execute("SELECT video_id, title, status, duration_s, record_count FROM videos")}
    audits = {vid: VideoAudit(vid, row["title"], row["status"], record_count=row["record_count"] or 0) for vid, row in videos.items()}
    report = AuditReport(collection)
    for point in points:
        report.points += 1
        if on_point:
            on_point(report.points)
        payload = point.get("payload") or {}
        video_id = payload.get("video_id")
        row = videos.get(video_id)
        if row is None:
            report.orphans += 1
            continue
        audit = audits[video_id]
        audit.points += 1
        problems = point_problems(point, row["duration_s"], resolver)
        if problems:
            report.bad_points += 1
            audit.bad_points += 1
            for problem in problems:
                if len(report.problems) < max_problems:
                    report.problems.append((str(point.get("id")), problem))
    for video_id, audit in audits.items():
        data = store.read_data(video_id, "records")
        audit.records = len(data["records"]) if data is not None else None
    report.videos = sorted(audits.values(), key=lambda a: (a.status != "ready", a.title or "", a.video_id))
    return report
