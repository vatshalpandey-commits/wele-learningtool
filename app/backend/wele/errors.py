"""Errors that carry an API error code (REST_API "API error codes").

Storage and library code raises :class:`WeleError`; the API turns it into the ``Error`` envelope with the
HTTP status of its code. Pipeline errors (``E_PROBE_FAILED`` ...) are not HTTP errors and use
``wele.worker.stages.StageError`` instead.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class WeleError(Exception):
    def __init__(self, code: str, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.details = code, message, dict(details or {})
