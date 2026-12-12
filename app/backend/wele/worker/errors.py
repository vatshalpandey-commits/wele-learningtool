"""Pipeline error codes and which ones retry by themselves (SQLITE_METADATA_SCHEMA "Error codes", WF-06 section 3)."""

from __future__ import annotations

# code -> automatic retry? True, False, or "once" (E_INTERNAL is retried one time only).
AUTO_RETRY: dict[str, bool | str] = {
    "E_UPLOAD_INCOMPLETE": False, "E_PROBE_FAILED": False, "E_NO_VIDEO_STREAM": False, "E_UNSUPPORTED_CODEC": False,
    "E_YT_UNAVAILABLE": False, "E_YT_RUNTIME": True, "E_GPU_OOM": True, "E_LEASE_TIMEOUT": True, "E_MODEL_LOAD": False,
    "E_OLLAMA_UNAVAILABLE": True, "E_QDRANT_UNAVAILABLE": True, "E_DISK_FULL": False, "E_CANCELLED": False,
    "E_INTERNAL": "once", "E_BUNDLE_INVALID": False, "E_ARCHIVE_UNAVAILABLE": False, "E_MODEL_DOWNLOAD": False,
    "E_BACKUP_TARGET_UNAVAILABLE": True,
}


def retries_automatically(code: str | None, attempt: int) -> bool:
    """Will a failure with ``code`` on attempt number ``attempt`` be retried without the user asking?"""
    rule = AUTO_RETRY.get(code or "", False)
    if rule == "once":
        return attempt == 1
    return bool(rule)


def plain_message(code: str) -> str:
    return {
        "E_GPU_OOM": "The GPU ran out of memory; retrying with a smaller batch",
        "E_LEASE_TIMEOUT": "Waited too long for the GPU", "E_CANCELLED": "Cancelled",
        "E_PROBE_FAILED": "The file could not be read", "E_NO_VIDEO_STREAM": "The file has no video",
        "E_UNSUPPORTED_CODEC": "This video format could not be converted for playback",
    }.get(code, code)
