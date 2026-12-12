"""``wele setup models`` hook for ``ocr.surya``.

Surya (0.17, the torch detection + recognition models) keeps its weights in its own cache
(``%LOCALAPPDATA%\\datalab\\datalab\\Cache\\models``) and downloads them from Datalab's model server, not from
Hugging Face. The hook downloads the two checkpoints the OCR stage uses (text detection and the recognition
foundation model) with Surya's own downloader, then records a revision built from the package version and
checkpoint names. At runtime the stage only loads files that are already complete, so it never goes online.

Surya's downloader calls ``requests.get`` without a timeout, so a connection that goes quiet hangs the download
forever (seen 2026-12-01: 73 MB in, then nothing). While the hook runs, Surya's ``requests.get`` gets a connect and
read timeout, and each checkpoint is tried up to ``ATTEMPTS`` times; Surya's downloader skips a checkpoint whose
files are already complete.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from wele.registry import register_download_hook

SURYA_FIX = "Check the internet connection and run `wele setup models --only ocr.surya` again."
TIMEOUT_S = (15.0, 60.0)  # (connect, read): the read timeout is per read, so a slow but moving download is fine
ATTEMPTS = 3
RETRY_DELAY_S = 5.0

log = logging.getLogger("wele.vision")


@contextlib.contextmanager
def _timeouts() -> Iterator[None]:
    """Give Surya's downloader a timeout for as long as the hook runs (only ``surya.common.s3`` sees it)."""
    import requests
    import surya.common.s3 as s3

    original = s3.requests
    s3.requests = SimpleNamespace(get=functools.partial(requests.get, timeout=TIMEOUT_S))  # type: ignore[assignment]
    try:
        yield
    finally:
        s3.requests = original


def _size(paths: list[Path]) -> int:
    return sum(f.stat().st_size for p in paths if p.is_dir() for f in p.rglob("*") if f.is_file())


def surya_hook(ctx: Any) -> Any:
    from wele.setup_models import DownloadOutcome, ProgressEvent
    from wele.vision import ocr

    try:
        dirs = ocr.surya_local_dirs()
        checkpoints = ocr.surya_checkpoints()
    except Exception as error:
        return DownloadOutcome("failed", message=f"surya-ocr is not installed properly: {type(error).__name__}",
                               fix="Run `uv sync` in app/backend")
    if ocr.surya_complete():
        return DownloadOutcome("present", revision=ocr.surya_revision(), size_bytes=_size(list(dirs.values())),
                               message="the Surya detection and recognition models are present")
    import surya.common.s3 as s3

    with _timeouts():
        for name, checkpoint in checkpoints.items():
            ctx.progress(ProgressEvent(ctx.spec.model_key, "downloading", message=f"Surya {name} model"))
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    dirs[name].mkdir(parents=True, exist_ok=True)
                    s3.download_directory(checkpoint.replace("s3://", ""), str(dirs[name]))
                    break
                except Exception as error:
                    if attempt == ATTEMPTS:
                        return DownloadOutcome("failed", message=f"Downloading the Surya {name} model failed after {ATTEMPTS}"
                                               f" tries: {type(error).__name__}: {error}"[:300], fix=SURYA_FIX)
                    log.warning("Surya %s download try %d failed (%s); trying again", name, attempt, type(error).__name__)
                    time.sleep(RETRY_DELAY_S)
                    # Reported before each retry, so a download the user stopped ends here (ADR-0033).
                    ctx.progress(ProgressEvent(ctx.spec.model_key, "downloading", message=f"Surya {name} model, try {attempt + 1}"))
    if not ocr.surya_complete():
        return DownloadOutcome("failed", message="The Surya download finished incomplete", fix=SURYA_FIX)
    return DownloadOutcome("downloaded", revision=ocr.surya_revision(), size_bytes=_size(list(dirs.values())),
                           message="Surya detection and recognition models downloaded")


def register_hooks() -> None:
    register_download_hook("ocr.surya", surya_hook)
