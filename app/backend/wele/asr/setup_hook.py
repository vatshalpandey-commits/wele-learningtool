"""``wele setup models`` hook for ``vad.silero``.

Silero VAD ships inside the ``silero-vad`` Python package, so there is nothing to download: the hook only
confirms that the package and its ONNX file are installed, and records the package version as the revision.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from wele.registry import register_download_hook

VAD_KEY = "vad.silero"


def silero_revision() -> str:
    from importlib.metadata import version

    return "silero" + version("silero-vad").replace(".", "")


def silero_hook(ctx: Any) -> Any:
    from wele.setup_models import DownloadOutcome

    try:
        revision = silero_revision()
        spec = importlib.util.find_spec("silero_vad")  # located without importing it (that would import torch)
        onnx = Path(list(spec.submodule_search_locations or [])[0]) / "data" / "silero_vad.onnx"  # type: ignore[union-attr]
        size = onnx.stat().st_size
    except Exception as error:
        return DownloadOutcome("failed", message=f"silero-vad is not installed properly: {type(error).__name__}",
                               fix="Run `uv sync` in app/backend")
    return DownloadOutcome("present", revision=revision, size_bytes=size,
                           message=f"bundled with the silero-vad package ({revision}); nothing to download")


def register_hooks() -> None:
    register_download_hook(VAD_KEY, silero_hook)
