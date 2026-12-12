"""Logging to ``local-storage/logs/<process>.log``, rotated daily and kept for 14 days
(ASSET_STORAGE_LAYOUT). One file per process (``api.log``, ``worker.log``); the console gets the same lines."""

from __future__ import annotations

import logging
import sys
import time
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from wele.storage.paths import PathResolver

LOG_FORMAT = "%(asctime)sZ %(levelname)-7s %(name)s: %(message)s"
KEEP_DAYS = 14
_MARK = "_wele_handler"


class DailyFileHandler(TimedRotatingFileHandler):
    """Rotate at midnight, keep 14 files. On Windows a file that something else has open cannot be
    renamed; then try again a minute later instead of losing the log line."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, when="midnight", backupCount=KEEP_DAYS, encoding="utf-8", delay=True)

    def doRollover(self) -> None:  # noqa: N802 (logging API)
        try:
            super().doRollover()
        except PermissionError:
            self.rolloverAt = int(time.time()) + 60
            if self.stream is None:
                self.stream = self._open()


def log_path(resolver: PathResolver, process: str) -> Path:
    return resolver.physical(f"local-storage/logs/{process}.log")


def configure_logging(resolver: PathResolver, process: str, *, level: int = logging.INFO, console: bool = True) -> Path:
    """Send the root logger to the process's log file (and the console). Idempotent. Returns the file."""
    path = log_path(resolver, process)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    for chatty in ("httpx", "httpcore"):  # one INFO line per request, including every /health probe and the guard self-test
        logging.getLogger(chatty).setLevel(max(level, logging.WARNING))
    formatter = logging.Formatter(LOG_FORMAT)
    formatter.converter = time.gmtime
    _drop_ours(root)
    handlers: list[logging.Handler] = [DailyFileHandler(path)]
    if console:
        handlers.append(logging.StreamHandler(sys.stderr))
    for handler in handlers:
        handler.setFormatter(formatter)
        setattr(handler, _MARK, True)
        root.addHandler(handler)
    return path


def _drop_ours(root: logging.Logger) -> None:
    for handler in list(root.handlers):
        if getattr(handler, _MARK, False):
            root.removeHandler(handler)
            handler.close()


def shutdown_logging() -> None:
    """Close the handlers that :func:`configure_logging` added (the log file stays closed afterwards)."""
    _drop_ours(logging.getLogger())
