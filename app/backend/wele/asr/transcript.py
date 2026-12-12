"""The effective transcript and transcript corrections (I10, WF-03 section 6, STAGE_ARTIFACTS rule 5).

``asr_segments`` is never rewritten. Corrections are appended to the video's ``asr_corrections``
artifact, and every later stage reads the transcript through :func:`effective_segments`: the ASR
segments with the latest correction of each segment applied.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from wele.asr.guards import correction_warnings
from wele.storage.artifacts import ArtifactInfo, ArtifactStore
from wele.timeutil import utc_now_iso

MAX_CORRECTION_CHARS = 2000


class SegmentNotFound(LookupError):
    pass


class TranscriptMissing(LookupError):
    """The video has no ``asr_segments`` artifact (not transcribed yet, or no audio)."""


def overlay(segments: Sequence[Mapping[str, Any]], corrections: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Apply corrections on top of ASR segments. The latest correction of a segment wins. Each returned segment
    is a copy with ``corrected`` (bool) added; a corrected segment keeps its times, language and engine."""
    latest: dict[str, Mapping[str, Any]] = {}
    for correction in sorted(corrections, key=lambda c: str(c["corrected_at"])):
        latest[str(correction["segment_id"])] = correction
    out: list[dict[str, Any]] = []
    for segment in segments:
        item = dict(segment)
        fix = latest.get(str(segment["segment_id"]))
        item["corrected"] = fix is not None
        if fix is not None:
            item["text"] = fix["corrected_text"]
        out.append(item)
    return out


@dataclass(frozen=True)
class EffectiveTranscript:
    segments: list[dict[str, Any]]
    asr_artifact: ArtifactInfo | None
    corrections_artifact: ArtifactInfo | None

    @property
    def input_ids(self) -> list[str]:
        """The artifact IDs a downstream stage lists in ``inputs`` (lineage)."""
        return [a.artifact_id for a in (self.asr_artifact, self.corrections_artifact) if a is not None]


def read_corrections(store: ArtifactStore, video_id: str) -> tuple[list[dict[str, Any]], ArtifactInfo | None]:
    info = store.current(video_id, "asr_corrections")
    if info is None:
        return [], None
    return list(store.read(info)["data"]["corrections"]), info


def effective_transcript(store: ArtifactStore, video_id: str) -> EffectiveTranscript:
    """The transcript every stage after ``asr`` reads. Raises :class:`TranscriptMissing` without ``asr_segments``."""
    asr = store.current(video_id, "asr_segments")
    if asr is None:
        raise TranscriptMissing(f"Video {video_id} has no transcript yet")
    segments = store.read(asr)["data"]["segments"]
    corrections, info = read_corrections(store, video_id)
    return EffectiveTranscript(overlay(segments, corrections), asr, info)


def effective_segments(store: ArtifactStore, video_id: str) -> list[dict[str, Any]]:
    return effective_transcript(store, video_id).segments


# Corrections --------------------------------------------------------------------------------------------

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _video_lock(video_id: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(video_id, threading.Lock())


@dataclass(frozen=True)
class CorrectionResult:
    segment_id: str
    text: str
    warnings: list[str]
    correction: dict[str, Any]
    artifact: ArtifactInfo


def normalize_text(text: str) -> str:
    """Trim the ends; keep the inside as typed (line breaks become spaces)."""
    return text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()


def append_correction(store: ArtifactStore, video_id: str, segment_id: str, text: str) -> CorrectionResult:
    """Validate and append one correction. Raises ``ValueError`` for empty or too long text,
    :class:`SegmentNotFound`, or :class:`TranscriptMissing`. A script mismatch is a warning, not an error."""
    corrected = normalize_text(text)
    if not corrected:
        raise ValueError("The corrected text must not be empty")
    if len(corrected) > MAX_CORRECTION_CHARS:
        raise ValueError(f"The corrected text must be at most {MAX_CORRECTION_CHARS} characters")
    with _video_lock(video_id):  # read-modify-write of the corrections artifact
        current = effective_transcript(store, video_id)
        segment = next((s for s in current.segments if s["segment_id"] == segment_id), None)
        if segment is None or current.asr_artifact is None:
            raise SegmentNotFound(f"No segment {segment_id} in the transcript of video {video_id}")
        corrections, _ = read_corrections(store, video_id)
        raw = store.read(current.asr_artifact)["data"]["segments"]
        original = next(s["text"] for s in raw if s["segment_id"] == segment_id)  # the ASR text, for the bake-off export
        entry = {"segment_id": segment_id, "original_text": original, "corrected_text": corrected,
                 "corrected_at": utc_now_iso()}
        if corrections and str(corrections[-1]["corrected_at"]) > entry["corrected_at"]:
            entry["corrected_at"] = str(corrections[-1]["corrected_at"])  # keep the list in time order
        info = store.write(
            video_id=video_id, artifact_type="asr_corrections", data={"corrections": [*corrections, entry]},
            inputs=[current.asr_artifact.artifact_id],
        )
    return CorrectionResult(segment_id, corrected, correction_warnings(segment["language"], corrected), entry, info)
