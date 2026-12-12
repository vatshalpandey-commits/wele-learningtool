"""Looking at the machine: executables, the GPU, and the local services.

Shared by ``GET /api/v1/health`` (a quick look) and ``wele doctor`` (a thorough one). Nothing here
changes anything, and every HTTP probe goes through the offline guard's client, so it can only
reach this PC.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def output(self) -> str:
        return (self.stdout + "\n" + self.stderr).strip()


def run_command(args: list[str | Path], *, timeout: float = 15.0) -> CommandResult | None:
    """Run a program and capture its output. ``None`` if it cannot be started or runs out of time."""
    try:
        done = subprocess.run(
            [str(a) for a in args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            creationflags=_NO_WINDOW,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return CommandResult(done.returncode, done.stdout, done.stderr)


def find_executable(name: str, configured: Path | str | None = None) -> Path | None:
    """The configured path if it exists, else the program on PATH."""
    if configured:
        path = Path(configured)
        if path.is_file():
            return path
    found = shutil.which(name)
    return Path(found) if found else None


# Local services -----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ServiceProbe:
    ok: bool
    detail: str | None = None
    body: object | None = None  # the decoded JSON answer, when there was one


def probe_http(client: httpx.Client, base_url: str, path: str, *, timeout: float = 1.5) -> ServiceProbe:
    """GET ``base_url + path``. The client is the guarded one, so only loopback URLs get through."""
    url = base_url.rstrip("/") + path
    try:
        response = client.get(url, timeout=timeout)
    except httpx.HTTPError as error:
        return ServiceProbe(False, _short_error(error, base_url))
    if response.status_code >= 400:
        return ServiceProbe(False, f"{url} answered HTTP {response.status_code}")
    try:
        body: object | None = response.json()
    except ValueError:
        body = response.text
    return ServiceProbe(True, None, body)


def _short_error(error: Exception, base_url: str) -> str:
    text = str(error).strip() or type(error).__name__
    if isinstance(error, httpx.ConnectError | httpx.ConnectTimeout):
        return f"nothing is listening at {base_url}"
    return text.splitlines()[0][:200]


# The GPU ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GpuInfo:
    name: str
    driver_version: str
    memory_total_mb: int
    compute_capability: str | None  # "12.0" for Blackwell
    cuda_version: str | None  # the newest CUDA the driver supports, e.g. "13.0"


_gpu_cache: tuple[float, GpuInfo | None] | None = None
_gpu_lock = threading.Lock()
GPU_CACHE_SECONDS = 30.0


def read_gpu_info(*, use_cache: bool = True) -> GpuInfo | None:
    """The first NVIDIA GPU, read with ``nvidia-smi``; ``None`` when there is no NVIDIA driver."""
    global _gpu_cache
    with _gpu_lock:
        if use_cache and _gpu_cache and time.monotonic() - _gpu_cache[0] < GPU_CACHE_SECONDS:
            return _gpu_cache[1]
        info = _query_nvidia_smi()
        _gpu_cache = (time.monotonic(), info)
        return info


def clear_gpu_cache() -> None:
    global _gpu_cache
    with _gpu_lock:
        _gpu_cache = None


def _query_nvidia_smi() -> GpuInfo | None:
    exe = find_executable("nvidia-smi")
    if exe is None:
        return None
    query = run_command(
        [exe, "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv,noheader,nounits"]
    )
    if query is None or not query.ok or not query.stdout.strip():
        return None
    return parse_nvidia_smi(query.stdout.splitlines()[0], _cuda_version(exe))


_CUDA_VERSION_RE = re.compile(r"CUDA (?:UMD )?Version:\s*([0-9]+\.[0-9]+)")


def parse_cuda_version(header: str) -> str | None:
    """The newest CUDA the driver supports, from the ``nvidia-smi`` banner. Older drivers print
    ``CUDA Version: 12.8``; newer ones ``CUDA UMD Version: 13.5``."""
    match = _CUDA_VERSION_RE.search(header)
    return match.group(1) if match else None


def _cuda_version(exe: Path) -> str | None:
    header = run_command([exe])
    return parse_cuda_version(header.stdout) if header is not None else None


def parse_nvidia_smi(line: str, cuda_version: str | None = None) -> GpuInfo | None:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        return None
    try:
        memory = int(float(parts[2]))
    except ValueError:
        return None
    capability = parts[3] if len(parts) > 3 and re.fullmatch(r"[0-9]+\.[0-9]+", parts[3]) else None
    return GpuInfo(parts[0], parts[1], memory, capability, cuda_version)


def version_tuple(text: str) -> tuple[int, ...]:
    """``'2025.11.12'`` -> ``(2025, 11, 12)``; ignores anything after the numbers."""
    match = re.match(r"\s*v?([0-9]+(?:\.[0-9]+)*)", text)
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()
