"""UTC timestamps in the contract format.

SQLITE_METADATA_SCHEMA: timestamps are ISO-8601 UTC text with milliseconds,
for example ``2026-11-04T10:15:30.123Z``. Fixed width, so they also sort correctly as text.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta


def utc_now() -> datetime:
    return datetime.now(UTC)


def to_iso(moment: datetime) -> str:
    """Format a datetime as ``YYYY-MM-DDTHH:MM:SS.mmmZ`` (truncated to milliseconds)."""
    moment = moment.astimezone(UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S") + f".{moment.microsecond // 1000:03d}Z"


def utc_now_iso() -> str:
    return to_iso(utc_now())


def from_iso(text: str) -> datetime:
    """Parse a contract timestamp (with or without the millisecond part)."""
    fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if "." in text else "%Y-%m-%dT%H:%M:%SZ"
    return datetime.strptime(text, fmt).replace(tzinfo=UTC)


def iso_after(seconds: float, *, now: datetime | None = None) -> str:
    """The timestamp ``seconds`` after ``now`` (default: the current time)."""
    return to_iso((now or utc_now()) + timedelta(seconds=seconds))
