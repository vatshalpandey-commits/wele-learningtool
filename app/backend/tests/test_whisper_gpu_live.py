"""Whisper on the GPU in a fresh process where nothing imported PyTorch first (2026-12-01).

CTranslate2 finds cuBLAS only through PyTorch's DLL folder. A job re-run from the `asr` stage in a newly started worker
loaded Whisper before anything had imported torch and failed with "Library cublas64_12.dll is not found or cannot be
loaded". This runs that order in a subprocess, so the test session's own torch import cannot hide it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

CODE = """
import sys
from pathlib import Path
import numpy as np
from huggingface_hub import snapshot_download
assert "torch" not in sys.modules
from wele.asr.engines import FasterWhisper, ResolvedModel
path = Path(snapshot_download("Systran/faster-whisper-small", local_files_only=True))
engine = FasterWhisper(ResolvedModel("asr.whisper-voice", "Systran/faster-whisper-small", path, "test"), device="cuda", compute_type="float16")
print("languages", engine.detect(np.zeros(16000 * 2, dtype=np.float32))[:1])
"""


@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="needs an NVIDIA GPU")
def test_whisper_runs_on_the_gpu_when_nothing_imported_torch_first() -> None:
    probe = subprocess.run([sys.executable, "-c", "from huggingface_hub import snapshot_download as s; s('Systran/faster-whisper-small', local_files_only=True)"],
                           capture_output=True, text=True, timeout=120)
    if probe.returncode != 0:
        pytest.skip("the small Whisper model is not downloaded")
    done = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "languages" in done.stdout
