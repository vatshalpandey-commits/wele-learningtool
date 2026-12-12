"""``wele doctor``: checks the toolchain, the services and the data folder .

Every check returns a :class:`CheckResult` shaped like ``SetupStatus.checks[]`` in api.schema.json
(``check``, ``status`` ok|warn|fail, ``detail``, ``fix``), so the first-run wizard can reuse the results.
A check that crashes is reported as a failure; the doctor always prints every check.
Python packages installed with the later modules (PyTorch, CTranslate2) read "not installed yet".
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import sqlite3
import sys
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from wele.config import Settings, is_inside_onedrive
from wele.offline_guard import OfflineGuard
from wele.registry import REGISTRY, UNRESOLVED_REVISION, effective_model_id, get_download_hook, load_download_hooks
from wele.setup_models import HuggingFaceHub, OllamaClient, SetupError
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.system import find_executable, probe_http, read_gpu_info, run_command, version_tuple

GB = 1_000_000_000


@dataclass(frozen=True)
class CheckResult:
    check: str
    status: str  # ok | warn | fail
    detail: str | None = None
    fix: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        return asdict(self)


def _ok(check: str, detail: str) -> CheckResult:
    return CheckResult(check, "ok", detail)


def _missing(check: str, what: str, fix: str) -> CheckResult:
    return CheckResult(check, "fail", f"{what} not found", fix)


def _text(args: list[str | Path], timeout: float = 20.0) -> str | None:
    done = run_command(args, timeout=timeout)
    return done.output if done is not None and done.ok else None


# Toolchain ----------------------------------------------------------------------------------------------

def _python() -> CheckResult:
    v = sys.version_info
    detail = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) == (3, 12):
        return _ok("Python", detail)
    return CheckResult("Python", "fail", detail, "WeLe targets Python 3.12: winget install Python.Python.3.12, then `uv sync`")


def _uv() -> CheckResult:
    exe = find_executable("uv")
    if exe is None:
        return _missing("uv", "uv", "winget install astral-sh.uv")
    out = _text([exe, "--version"]) or ""
    version = version_tuple(out.split()[1]) if len(out.split()) > 1 else ()
    if version and version < (0, 13):
        return CheckResult("uv", "warn", out.splitlines()[0], "Update uv (0.13 or newer): uv self update")
    return _ok("uv", out.splitlines()[0] if out else str(exe))


def _node() -> CheckResult:
    exe = find_executable("node")
    if exe is None:
        return _missing("Node.js", "node", "winget install OpenJS.NodeJS (26.x)")
    out = (_text([exe, "--version"]) or "").strip()
    if version_tuple(out)[:1] != (26,):
        return CheckResult("Node.js", "warn", out, "The frontend targets Node 26.x: winget install OpenJS.NodeJS")
    return _ok("Node.js", out)


def _nvidia() -> CheckResult:
    info = read_gpu_info(use_cache=False)
    if info is None:
        return CheckResult("NVIDIA driver", "fail", "no NVIDIA GPU or driver found (nvidia-smi)",
                           "Install the current NVIDIA driver with the NVIDIA app (CUDA 12.8 or newer is needed)")
    detail = (f"{info.name}, driver {info.driver_version}, CUDA {info.cuda_version or '?'}, "
              f"compute capability {info.compute_capability or '?'}, {info.memory_total_mb} MiB")
    # nvidia-smi does not always print the CUDA version; CUDA 12.8 needs driver 570 or newer on Windows.
    if info.cuda_version:
        supported = version_tuple(info.cuda_version) >= (12, 8)
    else:
        supported = version_tuple(info.driver_version) >= (570,)
    if not supported:
        return CheckResult("NVIDIA driver", "fail", detail, "Update the NVIDIA driver: it must support CUDA 12.8 or newer")
    if info.compute_capability not in (None, "12.0"):
        return CheckResult("NVIDIA driver", "warn", detail, "WeLe is tuned for Blackwell (compute capability 12.0)")
    return _ok("NVIDIA driver", detail)


FIX_SYNC = "Run `uv sync` in app/backend (the speech stack comes with the locked dependencies)"


def _torch() -> CheckResult:
    if importlib.util.find_spec("torch") is None:
        return CheckResult("PyTorch", "fail", "not installed", FIX_SYNC)
    fix = "Use a CUDA 12.8+ build of PyTorch (2.7 or newer): Blackwell (sm_120) needs it (R5)"
    try:
        import torch

        if not torch.cuda.is_available():
            return CheckResult("PyTorch", "fail", f"{torch.__version__}: CUDA is not available", fix)
        capability = torch.cuda.get_device_capability(0)
        a = torch.randn(64, 64, device="cuda", dtype=torch.float16)
        float((a @ a).float().sum().item())  # a float16 matrix multiply on the GPU
        detail = f"{torch.__version__}, {torch.cuda.get_device_name(0)}, compute capability {capability[0]}.{capability[1]}, float16 matmul ok"
        return _ok("PyTorch", detail) if capability == (12, 0) else CheckResult("PyTorch", "warn", detail, "Expected compute capability 12.0")
    except Exception as error:
        return CheckResult("PyTorch", "fail", f"{type(error).__name__}: {error}"[:200], fix)


def _ctranslate2() -> CheckResult:
    if importlib.util.find_spec("ctranslate2") is None:
        return CheckResult("CTranslate2", "fail", "not installed", FIX_SYNC)
    fix = "Use CTranslate2 4.5 or newer with CUDA 12.8 support, and set the compute type to float16 explicitly (R5)"
    try:
        import ctranslate2

        if hasattr(ctranslate2, "set_log_level"):  # its CUDA allocator notice would go to stdout (wele doctor --json)
            import logging

            ctranslate2.set_log_level(logging.WARNING)
        version = ctranslate2.__version__
        if version_tuple(version) < (4, 5):
            return CheckResult("CTranslate2", "fail", f"{version} is older than 4.5", fix)
        if "float16" not in ctranslate2.get_supported_compute_types("cuda"):
            return CheckResult("CTranslate2", "fail", f"{version}: float16 is not supported on this GPU", fix)
        import numpy

        view = ctranslate2.StorageView.from_array(numpy.ones((4, 4), dtype=numpy.float16))
        view.to_device(ctranslate2.Device.cuda)  # a float16 operation on the GPU
        return _ok("CTranslate2", f"{version}, float16 on CUDA ok")
    except Exception as error:
        return CheckResult("CTranslate2", "fail", f"{type(error).__name__}: {error}"[:200], fix)


def _package_version(name: str) -> str:
    from importlib.metadata import version

    return version(name)


def _faster_whisper() -> CheckResult:
    if importlib.util.find_spec("faster_whisper") is None:
        return CheckResult("faster-whisper", "fail", "not installed", FIX_SYNC)
    try:
        version = _package_version("faster-whisper")
        if version_tuple(version) < (1, 1):
            return CheckResult("faster-whisper", "fail", f"{version} is older than 1.1 (no detect_language)", FIX_SYNC)
        return _ok("faster-whisper", f"{version} (Whisper large-v3, float16 on the GPU, int8 on the CPU)")
    except Exception as error:
        return CheckResult("faster-whisper", "fail", f"{type(error).__name__}: {error}"[:200], FIX_SYNC)


def _silero() -> CheckResult:
    spec = importlib.util.find_spec("silero_vad")
    if spec is None:
        return CheckResult("Silero VAD", "fail", "not installed", FIX_SYNC)
    try:
        locations = list(spec.submodule_search_locations or [])
        onnx = Path(locations[0]) / "data" / "silero_vad.onnx" if locations else None
        if onnx is None or not onnx.is_file():
            return CheckResult("Silero VAD", "fail", "the bundled ONNX model is missing", FIX_SYNC)
        return _ok("Silero VAD", f"{_package_version('silero-vad')}, ONNX model bundled ({onnx.stat().st_size // 1024} KB, CPU)")
    except Exception as error:
        return CheckResult("Silero VAD", "fail", f"{type(error).__name__}: {error}"[:200], FIX_SYNC)


def _transformers() -> CheckResult:
    if importlib.util.find_spec("transformers") is None:
        return CheckResult("transformers", "fail", "not installed", FIX_SYNC)
    try:
        return _ok("transformers", f"{_package_version('transformers')} (IndicConformer via trust_remote_code)")
    except Exception as error:
        return CheckResult("transformers", "fail", f"{type(error).__name__}: {error}"[:200], FIX_SYNC)


def _ort_cuda_probe() -> str | None:
    """Load ONNX Runtime's CUDA provider library for real. Listing the provider is not enough: a build for another
    CUDA major version (e.g. CUDA 13 against PyTorch's CUDA 12.8) is listed but fails to load, and the sessions
    then run on the CPU without a word. Returns None when it loads, else the reason."""
    import ctypes
    import os

    try:
        import torch  # noqa: F401  (loads PyTorch's CUDA 12 libraries, which ONNX Runtime then uses)
    except Exception:
        pass
    import onnxruntime

    folder = Path(onnxruntime.__file__).parent / "capi"
    library = folder / ("onnxruntime_providers_cuda.dll" if os.name == "nt" else "libonnxruntime_providers_cuda.so")
    if not library.is_file():
        return "the CUDA provider library is not installed"
    try:
        if os.name == "nt":
            with os.add_dll_directory(str(folder)):
                ctypes.WinDLL(str(library))
        else:
            ctypes.CDLL(str(library))
    except OSError as error:
        return f"its CUDA provider does not load ({error})"[:200]
    return None


def _onnxruntime() -> CheckResult:
    if importlib.util.find_spec("onnxruntime") is None:
        return CheckResult("ONNX Runtime", "fail", "not installed", FIX_SYNC)
    try:
        import onnxruntime

        providers = onnxruntime.get_available_providers()
        detail = f"{onnxruntime.__version__}, providers: {', '.join(p.replace('ExecutionProvider', '') for p in providers)}"
        if "CUDAExecutionProvider" not in providers:
            return CheckResult("ONNX Runtime", "warn", detail, "Install onnxruntime-gpu (not onnxruntime) for IndicConformer on the GPU: `uv sync`")
        problem = _ort_cuda_probe()
        if problem:
            return CheckResult("ONNX Runtime", "fail", f"{onnxruntime.__version__}: {problem}",
                               "Use an onnxruntime-gpu build for CUDA 12 (the locked 1.23.x): `uv sync`. IndicConformer "
                               "otherwise runs on the CPU")
        return _ok("ONNX Runtime", detail + ", CUDA provider loads")
    except Exception as error:
        return CheckResult("ONNX Runtime", "fail", f"{type(error).__name__}: {error}"[:200], FIX_SYNC)


def _soundfile() -> CheckResult:
    if importlib.util.find_spec("soundfile") is None:
        return CheckResult("soundfile", "fail", "not installed", FIX_SYNC)
    try:
        import soundfile

        return _ok("soundfile", f"{soundfile.__version__}, {soundfile.__libsndfile_version__ and 'libsndfile ' + soundfile.__libsndfile_version__}")
    except Exception as error:
        return CheckResult("soundfile", "fail", f"{type(error).__name__}: {error}"[:200], FIX_SYNC)


def _ffmpeg(settings: Settings) -> list[CheckResult]:
    fix = 'winget install Gyan.FFmpeg (the "full" build, with NVENC), or set WELE_FFMPEG_PATH'
    ffmpeg = find_executable("ffmpeg", settings.ffmpeg_path)
    ffprobe = find_executable("ffprobe", settings.ffprobe_path)
    results = [
        _ok("FFmpeg", (_text([ffmpeg, "-version"]) or str(ffmpeg)).splitlines()[0]) if ffmpeg else _missing("FFmpeg", "ffmpeg", fix),
        _ok("FFprobe", (_text([ffprobe, "-version"]) or str(ffprobe)).splitlines()[0]) if ffprobe else _missing("FFprobe", "ffprobe", fix),
    ]
    if ffmpeg is None:
        results.append(CheckResult("FFmpeg NVENC", "fail", "needs FFmpeg", fix))
        return results
    encoders = _text([ffmpeg, "-hide_banner", "-encoders"]) or ""
    if "h264_nvenc" not in encoders:
        results.append(CheckResult("FFmpeg NVENC", "fail", "this FFmpeg build has no h264_nvenc encoder", fix))
        return results
    test = run_command([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=c=black:s=640x360:d=0.2:r=10", "-c:v", "h264_nvenc", "-f", "null", "-"], timeout=30)
    if test is not None and test.ok:
        results.append(_ok("FFmpeg NVENC", "h264_nvenc is available and encoded a test clip"))
    else:
        results.append(CheckResult("FFmpeg NVENC", "warn", "h264_nvenc is listed but a test encode failed",
                                   "Update the NVIDIA driver, and close other programs that use the encoder"))
    return results


# Services -----------------------------------------------------------------------------------------------

def _ollama(settings: Settings, client: httpx.Client) -> list[CheckResult]:
    fix = "Start the Ollama tray app (it listens on http://127.0.0.1:11434)"
    version = probe_http(client, settings.ollama_url, "/api/version", timeout=1.5)
    if not version.ok:
        return [CheckResult("Ollama", "fail", version.detail, fix),
                CheckResult("Ollama model qwen3.5:9b", "fail", "needs Ollama", fix)]
    number = version.body.get("version", "?") if isinstance(version.body, dict) else "?"
    results = [CheckResult("Ollama", "warn", f"{number} (0.40 or newer is expected)", "Update Ollama")
               if version_tuple(str(number)) and version_tuple(str(number)) < (0, 40) else _ok("Ollama", str(number))]
    tags = probe_http(client, settings.ollama_url, "/api/tags", timeout=3.0)
    names = {m.get("name") or m.get("model") for m in (tags.body.get("models", []) if isinstance(tags.body, dict) else [])}
    results.append(_ok("Ollama model qwen3.5:9b", "present") if "qwen3.5:9b" in names else CheckResult(
        "Ollama model qwen3.5:9b", "fail", "not pulled yet", "ollama pull qwen3.5:9b (or `wele setup models`)"))
    return results


def _qdrant(settings: Settings, client: httpx.Client) -> list[CheckResult]:
    exe = Path(settings.qdrant_exe)
    if exe.is_file():  # installed, just not running
        fix = (f"Start Qdrant: run qdrant.exe from {exe.parent} (runbook section 7), or start WeLe with wele-launcher, "
               "which starts it for you")
    else:
        fix = (f"Install Qdrant (GitHub release qdrant-x86_64-pc-windows-msvc.zip) so that {exe} exists (or set "
               "WELE_QDRANT_EXE), then start qdrant.exe from that folder (runbook sections 2, 3 and 7)")
    reach = probe_http(client, settings.qdrant_url, "/", timeout=1.5)
    results = [CheckResult("Qdrant", "fail", reach.detail, fix)]
    if reach.ok:
        number = reach.body.get("version", "?") if isinstance(reach.body, dict) else "?"
        old = version_tuple(str(number)) and version_tuple(str(number)) < (1, 19)
        results = [CheckResult("Qdrant", "warn", f"{number} (1.19 or newer is expected)", "Update Qdrant") if old else _ok("Qdrant", str(number))]
    config = Path(settings.qdrant_exe).parent / "config" / "config.yaml"
    if not config.is_file():
        results.append(CheckResult("Qdrant telemetry", "warn", f"cannot verify: {config} not found",
                                   "Create config/config.yaml next to qdrant.exe with `telemetry_disabled: true` (runbook section 3)"))
    else:
        found = re.search(r"^\s*telemetry_disabled\s*:\s*(true|false)", config.read_text("utf-8", "replace"), re.I | re.M)
        if found and found.group(1).lower() == "true":
            results.append(_ok("Qdrant telemetry", f"disabled in {config}"))
        else:
            results.append(CheckResult("Qdrant telemetry", "fail", f"not disabled in {config}", "Set `telemetry_disabled: true` and restart Qdrant (I7)"))
    return results


def _deno_ytdlp(settings: Settings) -> list[CheckResult]:
    results: list[CheckResult] = []
    deno = find_executable("deno")
    results.append(_ok("Deno", (_text([deno, "--version"]) or str(deno)).splitlines()[0]) if deno else _missing("Deno", "deno", "winget install DenoLand.Deno"))
    ytdlp = find_executable("yt-dlp", settings.ytdlp_path)
    if ytdlp is None:
        results.append(_missing("yt-dlp", "yt-dlp", "winget install yt-dlp.yt-dlp"))
    else:
        version = (_text([ytdlp, "--version"]) or "").strip()
        if version_tuple(version) < (2025, 11, 12):
            results.append(CheckResult("yt-dlp", "warn", version or "version unknown", "Update yt-dlp (2025.11.12 or newer): yt-dlp -U"))
        else:
            results.append(_ok("yt-dlp", version))
    return results


def _tesseract(settings: Settings) -> CheckResult:
    exe = find_executable("tesseract", settings.tesseract_path)
    if exe is None:
        return _missing("Tesseract", "tesseract", "winget install UB-Mannheim.TesseractOCR (tick Hindi, Tamil and Malayalam)")
    languages = set((_text([exe, "--list-langs"]) or "").split())
    missing = sorted({"mal", "tam", "hin", "eng"} - languages)
    if missing:
        return CheckResult("Tesseract", "fail", f"language packs missing: {', '.join(missing)}",
                           "Run the Tesseract installer again and tick Hindi, Tamil and Malayalam (English is always included)")
    return _ok("Tesseract", f"{exe} with mal, tam, hin, eng")


# Disk and data folder -----------------------------------------------------------------------------------

def _existing_parent(path: Path) -> Path:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def _disk(settings: Settings) -> CheckResult:
    free = shutil.disk_usage(_existing_parent(settings.data_root)).free
    detail = f"{free / GB:.0f} GB free where {settings.data_root} lives"
    if free < 20 * GB:
        return CheckResult("Free disk space", "fail", detail, "Free up space: the models alone need about 25-35 GB")
    if free < 50 * GB:
        return CheckResult("Free disk space", "warn", detail, "Free up space; videos need 0.7-3.4 GB per hour")
    return _ok("Free disk space", detail)


def _data_root(settings: Settings) -> CheckResult:
    root = settings.data_root
    if is_inside_onedrive(root):
        return CheckResult("Data root", "fail", f"{root} is inside OneDrive",
                           "Keep WELE_DATA_ROOT outside OneDrive, for example <repo>/local-storage (R6)")
    folder = _existing_parent(root)
    probe = folder / f".wele-doctor-{uuid.uuid4().hex[:8]}"
    try:
        probe.write_bytes(b"x")
        probe.unlink()
    except OSError as error:
        return CheckResult("Data root", "fail", f"{folder} is not writable: {error}", "Pick a folder you can write to (WELE_DATA_ROOT)")
    return _ok("Data root", f"{root} is writable, outside OneDrive" + ("" if root.exists() else " (created on first start)"))


def _encryption(settings: Settings) -> CheckResult:
    """ADR-0023: WeLe stores everything in the clear and relies on the drive's encryption, so it says whether there is one."""
    from wele.operations.firewall import bitlocker_state

    state = bitlocker_state(_existing_parent(settings.data_root))
    drive = _existing_parent(settings.data_root).resolve().drive or str(settings.data_root)
    fix = ("Turn on BitLocker or Device encryption for this drive in Windows Settings -> Privacy & security -> Device encryption. "
           "WeLe never changes it")
    if state is None:
        return CheckResult("Drive encryption", "warn", f"could not read the encryption state of {drive}", fix)
    if state.startswith("on") or state == "turning on":
        return _ok("Drive encryption", f"BitLocker is {state} for {drive}, where the library lives")
    return CheckResult("Drive encryption", "warn", f"BitLocker is {state} for {drive}: questions, transcripts and notes are readable "
                       "by anyone with the disk", fix)


def _folder_access(settings: Settings) -> CheckResult:
    """R24 (ADR-0017): whether other Windows accounts on this PC can read the data root. A warning, never a failure, so
    it does not stop the first-run wizard. Read only: WeLe never changes the folder's access list."""
    from wele.operations.folder_access import broad_readers, fix_command, read_entries

    folder = _existing_parent(settings.data_root)
    entries = read_entries(folder)
    if entries is None:
        return CheckResult("Data root access", "warn", f"could not read who may open {folder}", None)
    readers = broad_readers(entries)
    if not readers:
        return _ok("Data root access", f"only named accounts can open {folder}")
    return CheckResult("Data root access", "warn",
                       f"{', '.join(readers)} can read {folder}: other Windows accounts on this PC can open your lectures, "
                       "questions and notes",
                       f"Optional, if others use this PC: run in Command Prompt, with WeLe stopped: {fix_command(folder)}")


def _firewall() -> CheckResult:
    """ADR-0023: whether the optional Windows Firewall rules of ``wele firewall script`` are in place (read only)."""
    from wele.operations.firewall import rules_present

    count = rules_present()
    if count is None:
        return CheckResult("Offline firewall rules", "warn", "could not read Windows Firewall rules", None)
    if count:
        return _ok("Offline firewall rules", f"{count} WeLe rule(s) block outbound traffic (disable them before `wele setup models`)")
    return CheckResult("Offline firewall rules", "warn", "none: only WeLe's own guard keeps it offline",
                       "Optional: `wele firewall script` writes the rules; run that file as administrator")


# Running everything ---------------------------------------------------------------------------------------

def run_checks(settings: Settings) -> list[CheckResult]:
    """Run every check, in the order of the runbook. Never raises."""
    client = OfflineGuard(enabled=True).http_client("doctor")  # loopback only
    steps: list[tuple[str, Callable[[], CheckResult | list[CheckResult]]]] = [
        ("Python", _python), ("uv", _uv), ("Node.js", _node), ("NVIDIA driver", _nvidia), ("PyTorch", _torch),
        ("CTranslate2", _ctranslate2), ("faster-whisper", _faster_whisper), ("Silero VAD", _silero),
        ("transformers", _transformers), ("ONNX Runtime", _onnxruntime), ("soundfile", _soundfile), ("FFmpeg", lambda: _ffmpeg(settings)), ("Ollama", lambda: _ollama(settings, client)),
        ("Qdrant", lambda: _qdrant(settings, client)), ("Deno and yt-dlp", lambda: _deno_ytdlp(settings)),
        ("Tesseract", lambda: _tesseract(settings)), ("Free disk space", lambda: _disk(settings)),
        ("Data root", lambda: _data_root(settings)), ("Data root access", lambda: _folder_access(settings)),
        ("Drive encryption", lambda: _encryption(settings)),
        ("Offline firewall rules", _firewall),
    ]
    results: list[CheckResult] = []
    try:
        for name, step in steps:
            try:
                outcome = step()
            except Exception as error:  # a crashing check is a failed check, not a crashed doctor
                outcome = CheckResult(name, "fail", f"the check crashed: {type(error).__name__}: {error}"[:200])
            results.extend(outcome if isinstance(outcome, list) else [outcome])
    finally:
        client.close()
    return results


# Models -------------------------------------------------------------------------------------------------

FIX_SETUP = "wele setup models (needs the internet)"
FIX_SETUP_GATED = FIX_SETUP + "; first accept the model terms on Hugging Face and set HF_TOKEN for that run"


def _recorded_revisions(settings: Settings) -> dict[str, str]:
    """The revisions in the ``models`` table, read without creating or migrating anything."""
    db_path = PathResolver.from_settings(settings).db_path
    if not db_path.is_file():
        return {}
    try:
        conn = connect(db_path, read_only=True)
        try:
            return {row["model_key"]: row["revision"] for row in conn.execute("SELECT model_key, revision FROM models")}
        finally:
            conn.close()
    except sqlite3.Error:
        return {}


def _bundled(spec: Any, model_id: str, settings: Settings, hook: Callable[..., Any]) -> CheckResult:
    """A model that ships inside a Python package: its hook only looks at the installed package."""
    from wele.setup_models import DownloadContext

    outcome = hook(DownloadContext(spec, model_id, settings, None, lambda event: None))
    if outcome.status == "present":
        return _ok(f"Model {spec.model_key}", outcome.message)
    return CheckResult(f"Model {spec.model_key}", "fail", outcome.message, outcome.fix)


def _custom_files_present(model_key: str) -> bool:
    """Models with their own download (not the Hugging Face cache or Ollama): are their files still there? A recorded
    revision alone is not enough. Surya keeps its files under %LOCALAPPDATA%, which another Windows account or a
    sandboxed shell does not share (2026-12-01: doctor said OK while the OCR stage could not load Surya)."""
    if model_key == "ocr.surya":
        from wele.vision import ocr

        return ocr.surya_complete()
    if model_key == "query_lid.indiclid":
        from wele.qa import indiclid

        return indiclid.indiclid_complete()
    return True


def run_model_checks(settings: Settings, system: list[CheckResult] | None = None) -> list[CheckResult]:
    """One row per registry entry (runbook section 4: "every model row should read OK").

    A model is OK when its revision was recorded by ``wele setup models`` and the files are still there:
    in the Hugging Face cache, or in Ollama."""
    load_download_hooks()
    revisions = _recorded_revisions(settings)
    hub = HuggingFaceHub()
    client = OfflineGuard(enabled=True).http_client("doctor")
    ollama_tags: list[dict[str, str] | None] = []  # looked up at most once; None when Ollama is not running

    def tags() -> dict[str, str] | None:
        if not ollama_tags:
            try:
                ollama_tags.append(OllamaClient(settings.ollama_url, client).tags())
            except SetupError:
                ollama_tags.append(None)
        return ollama_tags[0]

    rows: list[CheckResult] = []
    try:
        for spec in REGISTRY:
            check = f"Model {spec.model_key}"
            model_id = effective_model_id(spec, settings)
            recorded = revisions.get(spec.model_key)
            resolved = recorded if recorded and recorded != UNRESOLVED_REVISION else None
            fix = FIX_SETUP_GATED if spec.gated else FIX_SETUP
            try:
                if spec.source == "system":
                    tesseract = next((r for r in system or [] if r.check == "Tesseract"), None)
                    rows.append(CheckResult(check, tesseract.status if tesseract else "warn",
                                            "comes with Tesseract; see the Tesseract check above",
                                            tesseract.fix if tesseract and tesseract.status != "ok" else None))
                elif spec.source == "bundled" and (hook := get_download_hook(spec.model_key)) is not None:
                    rows.append(_bundled(spec, model_id, settings, hook))
                elif resolved:
                    if spec.source == "custom" and not _custom_files_present(spec.model_key):
                        rows.append(CheckResult(check, "fail", f"revision {resolved[:12]} is recorded but its files are not on this PC "
                                                "(for this Windows account)", f"wele setup models --only {spec.model_key}"))
                    elif spec.source == "huggingface" and hub.cached_revision(model_id, spec.hf_ignore_patterns) != resolved:
                        rows.append(CheckResult(check, "fail", f"revision {resolved[:12]} is recorded but the files are not in "
                                                "the local cache", fix))
                    elif spec.source == "ollama" and (found := tags()) is not None and found.get(model_id) != resolved:
                        rows.append(CheckResult(check, "fail", f"{model_id} is no longer in Ollama at revision {resolved[:12]}", fix))
                    else:
                        rows.append(_ok(check, f"{model_id} @ {resolved[:12]}"))
                elif spec.source in ("bundled", "custom") and get_download_hook(spec.model_key) is None:
                    rows.append(CheckResult(check, "warn", f"not installed yet ({spec.hook_module})"))
                elif spec.optional:
                    rows.append(CheckResult(check, "warn", "optional deep-mode model, not downloaded",
                                            "wele setup models --include-optional (about 23 GB)"))
                elif spec.source == "huggingface" and hub.cached_revision(model_id, spec.hf_ignore_patterns):
                    rows.append(CheckResult(check, "fail", "in the local cache, but not recorded for this data root yet",
                                            "wele setup models, or Download in the setup wizard (no internet needed: it only "
                                            "records the cached files)"))
                else:
                    rows.append(CheckResult(check, "fail", "not downloaded yet", fix))
            except Exception as error:
                rows.append(CheckResult(check, "fail", f"the check crashed: {type(error).__name__}: {error}"[:200]))
    finally:
        client.close()
    return rows


def render(results: list[CheckResult], models: list[CheckResult] | None = None) -> str:
    """Plain ASCII, so it prints the same in any Windows console."""
    tags = {"ok": "[ OK ]", "warn": "[WARN]", "fail": "[FAIL]"}
    everything = results + (models or [])
    width = max(len(r.check) for r in everything)

    def block(rows: list[CheckResult]) -> list[str]:
        lines: list[str] = []
        for r in rows:
            lines.append(f"{tags[r.status]} {r.check.ljust(width)}  {r.detail or ''}".rstrip())
            if r.fix and r.status != "ok":
                lines.append(f"       fix: {r.fix}")
        return lines

    lines = ["WeLe doctor", ""]
    if models is not None:
        lines += ["System", *block(results), "", "Models", *block(models)]
    else:
        lines += block(results)
    counts = {s: sum(1 for r in everything if r.status == s) for s in ("ok", "warn", "fail")}
    lines += ["", f"{counts['ok']} ok, {counts['warn']} warning(s), {counts['fail']} failed"]
    return "\n".join(lines)
