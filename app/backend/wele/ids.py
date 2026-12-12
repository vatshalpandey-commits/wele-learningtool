"""Deterministic IDs (VECTOR_RECORD_SCHEMA "Identity rules", AD-04).

* ``video_id``  = UUIDv5(NS_VIDEO, "sha256:<64 lowercase hex>"): the same file always gets the same ID.
* ``record_id`` = UUIDv5(NS_RECORD, "<video_id>|<content_type>|<start_ms>|<seq>"): re-running a stage
  reproduces the same record IDs, so it overwrites instead of duplicating.
"""

from __future__ import annotations

import re
import uuid

NS_VIDEO = uuid.uuid5(uuid.NAMESPACE_URL, "urn:wele:video")
NS_RECORD = uuid.uuid5(uuid.NAMESPACE_URL, "urn:wele:record")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
FRAME_ID_RE = re.compile(r"^kf_[0-9]{5,}$")


def video_id_for(sha256_hex: str) -> str:
    if not _SHA256_RE.fullmatch(sha256_hex):
        raise ValueError("sha256 must be 64 lowercase hex characters")
    return str(uuid.uuid5(NS_VIDEO, f"sha256:{sha256_hex}"))


def record_id_for(video_id: str, content_type: str, start_s: float, seq: int = 0) -> str:
    start_ms = round(start_s * 1000)
    return str(uuid.uuid5(NS_RECORD, f"{video_id}|{content_type}|{start_ms}|{seq}"))


def is_uuid(value: object) -> bool:
    return isinstance(value, str) and UUID_RE.fullmatch(value) is not None
