"""``wele doctor``: every check, against a faked machine, plus one honest run on the real one."""

from __future__ import annotations

import importlib.util
import sys
import types
from collections import namedtuple
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from wele import doctor
from wele.config import Settings, load_settings
from wele.contracts.validate import validate
from wele.doctor import CheckResult, render, run_checks, run_model_checks
from wele.setup_models import SetupError
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.system import CommandResult, GpuInfo, ServiceProbe

CHECK_NAMES = [
    "Python", "uv", "Node.js", "NVIDIA driver", "PyTorch", "CTranslate2", "faster-whisper", "Silero VAD", "transformers",
    "ONNX Runtime", "soundfile", "FFmpeg", "FFprobe", "FFmpeg NVENC",
    "Ollama", "Ollama model qwen3.5:9b", "Qdrant", "Qdrant telemetry", "Deno", "yt-dlp", "Tesseract",
    "Free disk space", "Data root", "Data root access", "Drive encryption", "Offline firewall rules",  # R24, ADR-0023
]
ENCODERS = " V....D libx264              libx264 H.264\n V....D h264_nvenc           NVIDIA NVENC H.264 encoder\n"


class World:
    """A pretend PC: which programs exist, what they print, and what the local services answer."""

    def __init__(self) -> None:
        self.programs = {"uv", "node", "ffmpeg", "ffprobe", "deno", "yt-dlp", "tesseract"}
        self.output = {
            "uv": "uv 0.13.6 (329bf9448 2026-10-26 x86_64-pc-windows-msvc)",
            "node": "v26.13.0",
            "ffmpeg": "ffmpeg version 7.1-full_build-www.gyan.dev Copyright (c) 2000-2025 the FFmpeg developers",
            "ffprobe": "ffprobe version 7.1-full_build-www.gyan.dev Copyright (c) 2007-2025 the FFmpeg developers",
            "deno": "deno 2.1.4 (stable, release, x86_64-pc-windows-msvc)\nv8 13.0.245.12\ntypescript 5.6.2",
            "yt-dlp": "2025.11.12",
            "tesseract": "List of available languages (4):\neng\nhin\nmal\ntam\n",
        }
        self.encoders = ENCODERS
        self.nvenc_works = True
        self.gpu: GpuInfo | None = GpuInfo("NVIDIA GeForce RTX 5070 Ti Laptop GPU", "621.01", 12227, "12.0", "13.5")
        self.ollama: ServiceProbe = ServiceProbe(True, None, {"version": "0.40.14"})
        self.ollama_models = ["qwen3.5:9b", "qwen3.6:35b-a3b-coding"]
        self.qdrant: ServiceProbe = ServiceProbe(True, None, {"title": "qdrant - vector search engine", "version": "1.19.0"})

    def which(self, name: str, configured: Any = None) -> Path | None:
        return Path(f"C:/fake/{name}.exe") if name in self.programs else None

    def run(self, args: list[Any], timeout: float = 15.0) -> CommandResult | None:
        name = Path(str(args[0])).stem.lower()
        rest = [str(a) for a in args[1:]]
        if name not in self.programs:
            return None
        if name == "ffmpeg" and rest[:2] == ["-hide_banner", "-encoders"]:
            return CommandResult(0, self.encoders, "")
        if name == "ffmpeg" and "h264_nvenc" in rest:
            return CommandResult(0 if self.nvenc_works else 1, "", "" if self.nvenc_works else "No NVENC capable devices found")
        return CommandResult(0, self.output[name], "")

    def probe(self, client: Any, base_url: str, path: str, *, timeout: float = 1.5) -> ServiceProbe:
        if ":11434" in base_url:
            if path == "/api/tags":
                return ServiceProbe(True, None, {"models": [{"name": m} for m in self.ollama_models]}) if self.ollama.ok else self.ollama
            return self.ollama
        return self.qdrant


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()
    monkeypatch.setattr(doctor, "find_executable", w.which)
    monkeypatch.setattr(doctor, "run_command", w.run)
    monkeypatch.setattr(doctor, "read_gpu_info", lambda use_cache=True: w.gpu)
    monkeypatch.setattr(doctor, "probe_http", w.probe)
    # A healthy PyTorch and CTranslate2 (fakes: the tests never touch the real GPU).
    install(monkeypatch, torch=fake_torch(), ctranslate2=fake_ctranslate2()[0])
    monkeypatch.setattr(doctor, "_ort_cuda_probe", lambda: None)
    from wele.operations import firewall, folder_access

    monkeypatch.setattr(firewall, "bitlocker_state", lambda path, run=None: "on")  # ADR-0023: read-only checks, faked here
    monkeypatch.setattr(firewall, "rules_present", lambda run=None: 3)
    monkeypatch.setattr(folder_access, "read_entries", lambda path, run=None: [folder_access.Entry("S-1-5-18", True, 2032127)])  # R24
    return w


@pytest.fixture
def doctor_settings(tmp_path: Path) -> Settings:
    qdrant = tmp_path / "qdrant"
    (qdrant / "config").mkdir(parents=True)
    (qdrant / "config" / "config.yaml").write_text("service:\n  host: 127.0.0.1\ntelemetry_disabled: true\n", encoding="utf-8")
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", qdrant_exe=qdrant / "qdrant.exe")


def by_name(results: list[CheckResult]) -> dict[str, CheckResult]:
    return {r.check: r for r in results}


# The healthy machine ------------------------------------------------------------------------------------

def test_a_healthy_machine_is_all_ok_except_what_later_prompts_install(world: World, doctor_settings: Settings) -> None:
    results = run_checks(doctor_settings)
    assert [r.check for r in results] == CHECK_NAMES
    found = by_name(results)
    for name in CHECK_NAMES:
        assert found[name].status == "ok", (name, found[name])
    assert "RTX 5070 Ti" in found["NVIDIA driver"].detail and "CUDA 13.5" in found["NVIDIA driver"].detail  # type: ignore[operator]
    assert found["Python"].detail.startswith("3.12")  # type: ignore[union-attr]
    assert "7.1" in found["FFmpeg"].detail  # type: ignore[operator]
    assert found["Ollama model qwen3.5:9b"].detail == "present"
    assert found["Tesseract"].detail.endswith("with mal, tam, hin, eng")  # type: ignore[union-attr]


def test_every_result_has_the_shape_of_the_setup_status_contract(world: World, doctor_settings: Settings) -> None:
    results = run_checks(doctor_settings)
    assert all(r.status in ("ok", "warn", "fail") for r in results)
    validate("api.schema.json", "SetupStatus", {"setup_complete": False, "checks": [r.as_dict() for r in results], "models": []})


# Programs that are not installed ------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("program", "check", "winget"),
    [("uv", "uv", "astral-sh.uv"), ("node", "Node.js", "OpenJS.NodeJS"), ("ffmpeg", "FFmpeg", "Gyan.FFmpeg"),
     ("ffprobe", "FFprobe", "Gyan.FFmpeg"), ("deno", "Deno", "DenoLand.Deno"), ("yt-dlp", "yt-dlp", "yt-dlp.yt-dlp"),
     ("tesseract", "Tesseract", "UB-Mannheim.TesseractOCR")],
)
def test_a_missing_program_fails_with_its_install_command(
    world: World, doctor_settings: Settings, program: str, check: str, winget: str
) -> None:
    world.programs.discard(program)
    found = by_name(run_checks(doctor_settings))
    assert found[check].status == "fail" and "not found" in found[check].detail  # type: ignore[operator]
    assert winget in found[check].fix  # type: ignore[operator]
    others_ok = [n for n in CHECK_NAMES if n not in (check, "PyTorch", "CTranslate2", "FFmpeg NVENC")]
    assert all(found[n].status == "ok" for n in others_ok), "one missing program does not break the other checks"


def test_without_ffmpeg_nvenc_cannot_be_checked_and_fails_too(world: World, doctor_settings: Settings) -> None:
    world.programs.discard("ffmpeg")
    nvenc = by_name(run_checks(doctor_settings))["FFmpeg NVENC"]
    assert nvenc.status == "fail" and nvenc.detail == "needs FFmpeg" and "Gyan.FFmpeg" in nvenc.fix  # type: ignore[operator]


def test_the_install_fix_names_the_full_ffmpeg_build(world: World, doctor_settings: Settings) -> None:
    world.programs.discard("ffprobe")
    assert '"full" build' in by_name(run_checks(doctor_settings))["FFprobe"].fix  # type: ignore[operator]


# Versions and extras ------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("program", "check", "printed", "fix_has"),
    [("uv", "uv", "uv 0.12.1 (abc 2025-01-01)", "uv self update"), ("node", "Node.js", "v22.1.0", "26.x"),
     ("yt-dlp", "yt-dlp", "2025.10.1", "yt-dlp -U")],
)
def test_an_old_version_is_a_warning_with_the_update_command(
    world: World, doctor_settings: Settings, program: str, check: str, printed: str, fix_has: str
) -> None:
    world.output[program] = printed
    result = by_name(run_checks(doctor_settings))[check]
    assert result.status == "warn" and fix_has in result.fix  # type: ignore[operator]


def test_ffmpeg_without_nvenc_fails(world: World, doctor_settings: Settings) -> None:
    world.encoders = " V....D libx264 libx264 H.264\n"
    nvenc = by_name(run_checks(doctor_settings))["FFmpeg NVENC"]
    assert nvenc.status == "fail" and "no h264_nvenc" in nvenc.detail and "Gyan.FFmpeg" in nvenc.fix  # type: ignore[operator]


def test_nvenc_that_is_listed_but_does_not_encode_is_a_warning(world: World, doctor_settings: Settings) -> None:
    world.nvenc_works = False
    nvenc = by_name(run_checks(doctor_settings))["FFmpeg NVENC"]
    assert nvenc.status == "warn" and "test encode failed" in nvenc.detail  # type: ignore[operator]


def test_tesseract_needs_all_four_language_packs(world: World, doctor_settings: Settings) -> None:
    world.output["tesseract"] = "List of available languages (2):\neng\nhin\n"
    result = by_name(run_checks(doctor_settings))["Tesseract"]
    assert result.status == "fail" and "mal, tam" in result.detail  # type: ignore[operator]
    assert "Malayalam" in result.fix  # type: ignore[operator]


# The GPU ------------------------------------------------------------------------------------------------

def gpu(cuda: str | None, capability: str | None = "12.0", driver: str = "621.01") -> GpuInfo:
    return GpuInfo("NVIDIA GeForce RTX 5070 Ti Laptop GPU", driver, 12227, capability, cuda)


@pytest.mark.parametrize(
    ("info", "status"),
    [(None, "fail"), (gpu("12.4", driver="551.86"), "fail"), (gpu("12.8"), "ok"), (gpu("13.5"), "ok"),
     (gpu(None), "ok"),  # nvidia-smi sometimes prints no CUDA version: judged by the driver (570 or newer)
     (gpu(None, driver="560.94"), "fail"), (gpu("13.5", "8.9"), "warn")],
)
def test_the_nvidia_driver_check(world: World, doctor_settings: Settings, info: GpuInfo | None, status: str) -> None:
    world.gpu = info
    result = by_name(run_checks(doctor_settings))["NVIDIA driver"]
    assert result.status == status, result
    if status != "ok":
        assert result.fix


# PyTorch and CTranslate2, when a later prompt has installed them -----------------------------------------

class _Tensor:
    def __matmul__(self, other: Any) -> _Tensor:
        return self

    def float(self) -> _Tensor:
        return self

    def sum(self) -> _Tensor:
        return self

    def item(self) -> float:
        return 3.0


def fake_torch(*, available: bool = True, capability: tuple[int, int] = (12, 0), broken: bool = False) -> types.ModuleType:
    module = types.ModuleType("torch")
    module.__version__ = "2.8.0+cu128"  # type: ignore[attr-defined]
    module.float16 = "float16"  # type: ignore[attr-defined]

    def randn(*args: Any, **kwargs: Any) -> _Tensor:
        if broken:
            raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
        return _Tensor()

    module.randn = randn  # type: ignore[attr-defined]
    module.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: available, get_device_capability=lambda index: capability,
        get_device_name=lambda index: "NVIDIA GeForce RTX 5070 Ti Laptop GPU")
    return module


def install(monkeypatch: pytest.MonkeyPatch, **modules: types.ModuleType) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: object() if name in modules else real(name, *a, **k))
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize(
    ("kwargs", "status", "detail_has"),
    [({}, "ok", "float16 matmul ok"), ({"available": False}, "fail", "CUDA is not available"),
     ({"capability": (8, 9)}, "warn", "compute capability 8.9"), ({"broken": True}, "fail", "no kernel image")],
)
def test_the_pytorch_check(
    world: World, doctor_settings: Settings, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], status: str, detail_has: str
) -> None:
    install(monkeypatch, torch=fake_torch(**kwargs))
    result = by_name(run_checks(doctor_settings))["PyTorch"]
    assert result.status == status and detail_has in result.detail, result  # type: ignore[operator]
    if status == "fail":
        assert "CUDA 12.8+" in result.fix  # type: ignore[operator]


def fake_ctranslate2(version: str = "4.6.0", types_: set[str] | None = None) -> tuple[types.ModuleType, types.ModuleType]:
    ct2 = types.ModuleType("ctranslate2")
    ct2.__version__ = version  # type: ignore[attr-defined]
    ct2.get_supported_compute_types = lambda device: {"float16", "int8"} if types_ is None else types_  # type: ignore[attr-defined]
    ct2.Device = types.SimpleNamespace(cuda="cuda")  # type: ignore[attr-defined]
    ct2.StorageView = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_array=lambda array: types.SimpleNamespace(to_device=lambda device: None))
    numpy = types.ModuleType("numpy")
    numpy.float16 = "float16"  # type: ignore[attr-defined]
    numpy.ones = lambda shape, dtype=None: object()  # type: ignore[attr-defined]
    return ct2, numpy


@pytest.mark.parametrize(
    ("version", "supported", "status", "detail_has"),
    [("4.6.0", None, "ok", "float16 on CUDA ok"), ("4.4.0", None, "fail", "older than 4.5"),
     ("4.6.0", {"int8"}, "fail", "float16 is not supported")],
)
def test_the_ctranslate2_check(
    world: World, doctor_settings: Settings, monkeypatch: pytest.MonkeyPatch, version: str, supported: set[str] | None,
    status: str, detail_has: str,
) -> None:
    ct2, numpy = fake_ctranslate2(version, supported)
    install(monkeypatch, ctranslate2=ct2, numpy=numpy)
    result = by_name(run_checks(doctor_settings))["CTranslate2"]
    assert result.status == status and detail_has in result.detail, result  # type: ignore[operator]
    if status == "fail":
        assert "4.5" in result.fix and "float16" in result.fix  # type: ignore[operator]


# Services -----------------------------------------------------------------------------------------------

def test_ollama_that_is_not_running_fails_both_of_its_rows(world: World, doctor_settings: Settings) -> None:
    world.ollama = ServiceProbe(False, "nothing is listening at http://127.0.0.1:11434")
    found = by_name(run_checks(doctor_settings))
    assert found["Ollama"].status == "fail" and "nothing is listening" in found["Ollama"].detail  # type: ignore[operator]
    assert "tray app" in found["Ollama"].fix  # type: ignore[operator]
    assert (found["Ollama model qwen3.5:9b"].status, found["Ollama model qwen3.5:9b"].detail) == ("fail", "needs Ollama")


def test_a_missing_vision_model_says_how_to_pull_it(world: World, doctor_settings: Settings) -> None:
    world.ollama_models = ["llama3:8b"]
    row = by_name(run_checks(doctor_settings))["Ollama model qwen3.5:9b"]
    assert row.status == "fail" and "ollama pull qwen3.5:9b" in row.fix  # type: ignore[operator]


def test_an_old_ollama_is_a_warning(world: World, doctor_settings: Settings) -> None:
    world.ollama = ServiceProbe(True, None, {"version": "0.39.2"})
    assert by_name(run_checks(doctor_settings))["Ollama"].status == "warn"


def test_qdrant_that_is_not_installed_fails_with_the_install_steps(world: World, doctor_settings: Settings, tmp_path: Path) -> None:
    world.qdrant = ServiceProbe(False, "nothing is listening at http://127.0.0.1:6333")
    missing = tmp_path / "no-qdrant" / "qdrant.exe"
    row = by_name(run_checks(doctor_settings.model_copy(update={"qdrant_exe": missing})))["Qdrant"]
    assert row.status == "fail" and "qdrant-x86_64-pc-windows-msvc.zip" in row.fix and str(missing) in row.fix  # type: ignore[operator]


def test_qdrant_that_is_installed_but_not_running_says_to_start_it(world: World, doctor_settings: Settings, tmp_path: Path) -> None:
    world.qdrant = ServiceProbe(False, "nothing is listening at http://127.0.0.1:6333")
    exe = tmp_path / "qdrant" / "qdrant.exe"
    exe.parent.mkdir(exist_ok=True)
    exe.write_bytes(b"")
    row = by_name(run_checks(doctor_settings.model_copy(update={"qdrant_exe": exe})))["Qdrant"]
    assert row.status == "fail" and row.fix.startswith("Start Qdrant") and "Install" not in row.fix  # type: ignore[union-attr]
    assert str(exe.parent) in row.fix and "wele-launcher" in row.fix  # type: ignore[operator]


def test_an_old_qdrant_is_a_warning(world: World, doctor_settings: Settings) -> None:
    world.qdrant = ServiceProbe(True, None, {"version": "1.18.2"})
    assert by_name(run_checks(doctor_settings))["Qdrant"].status == "warn"


@pytest.mark.parametrize(
    ("yaml", "status", "detail_has"),
    [("telemetry_disabled: true\n", "ok", "disabled in"), ("telemetry_disabled: TRUE # off\n", "ok", "disabled in"),
     ("telemetry_disabled: false\n", "fail", "not disabled"), ("service:\n  host: 127.0.0.1\n", "fail", "not disabled"),
     ("# telemetry_disabled: true\n", "fail", "not disabled")],
)
def test_the_qdrant_telemetry_check_reads_its_config(
    world: World, doctor_settings: Settings, yaml: str, status: str, detail_has: str
) -> None:
    (doctor_settings.qdrant_exe.parent / "config" / "config.yaml").write_text(yaml, encoding="utf-8")
    row = by_name(run_checks(doctor_settings))["Qdrant telemetry"]
    assert row.status == status and detail_has in row.detail, row  # type: ignore[operator]
    if status == "fail":
        assert "telemetry_disabled: true" in row.fix  # type: ignore[operator]


def test_telemetry_that_cannot_be_checked_is_a_warning(world: World, tmp_path: Path) -> None:
    settings = load_settings(env_file=None, data_root=tmp_path / "ls", qdrant_exe=tmp_path / "nowhere" / "qdrant.exe")
    row = by_name(run_checks(settings))["Qdrant telemetry"]
    assert row.status == "warn" and "cannot verify" in row.detail and "config.yaml" in row.fix  # type: ignore[operator]


# Disk and data folder -----------------------------------------------------------------------------------

Usage = namedtuple("Usage", "total used free")


@pytest.mark.parametrize(("free_gb", "status"), [(633, "ok"), (50, "ok"), (49, "warn"), (20, "warn"), (19, "fail"), (0, "fail")])
def test_free_disk_space_thresholds(
    world: World, doctor_settings: Settings, monkeypatch: pytest.MonkeyPatch, free_gb: int, status: str
) -> None:
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda path: Usage(10**12, 0, free_gb * 1_000_000_000))
    row = by_name(run_checks(doctor_settings))["Free disk space"]
    assert row.status == status and f"{free_gb} GB free" in row.detail  # type: ignore[operator]
    if status != "ok":
        assert row.fix


def test_the_data_root_must_be_writable(world: World, doctor_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    ok = by_name(run_checks(doctor_settings))["Data root"]
    assert ok.status == "ok" and "created on first start" in ok.detail  # type: ignore[operator]

    real = Path.write_bytes

    def refuse(self: Path, data: bytes) -> int:
        if self.name.startswith(".wele-doctor"):
            raise PermissionError("Access is denied")
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", refuse)
    bad = by_name(run_checks(doctor_settings))["Data root"]
    assert bad.status == "fail" and "not writable" in bad.detail and "WELE_DATA_ROOT" in bad.fix  # type: ignore[operator]


def test_a_data_root_in_onedrive_fails(world: World) -> None:
    settings = Settings.model_construct(data_root=Path(r"C:\Users\vatsh\OneDrive\WeLe\local-storage"))
    row = doctor._data_root(settings)
    assert row.status == "fail" and "OneDrive" in row.detail and "WELE_DATA_ROOT" in row.fix  # type: ignore[operator]


def test_a_data_root_that_exists_is_just_ok(world: World, doctor_settings: Settings) -> None:
    doctor_settings.data_root.mkdir(parents=True)
    row = by_name(run_checks(doctor_settings))["Data root"]
    assert row.status == "ok" and "created on first start" not in row.detail  # type: ignore[operator]
    assert list(doctor_settings.data_root.iterdir()) == [], "the doctor leaves nothing behind"


# Robustness ---------------------------------------------------------------------------------------------

def test_a_check_that_crashes_is_reported_and_the_rest_still_run(
    world: World, doctor_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode() -> CheckResult:
        raise RuntimeError("the registry is locked")

    monkeypatch.setattr(doctor, "_node", explode)
    results = run_checks(doctor_settings)
    assert [r.check for r in results] == CHECK_NAMES
    crashed = by_name(results)["Node.js"]
    assert crashed.status == "fail" and "the check crashed: RuntimeError: the registry is locked" in crashed.detail  # type: ignore[operator]
    assert by_name(results)["Tesseract"].status == "ok"


# Models -------------------------------------------------------------------------------------------------

class FakeHub:
    cached: dict[str, str] = {}

    def cached_revision(self, repo_id: str, ignore_patterns: tuple[str, ...] = ()) -> str | None:
        return self.cached.get(repo_id)


class FakeOllamaClient:
    tags_result: dict[str, str] | None = {}

    def __init__(self, base_url: str, client: Any) -> None:
        pass

    def tags(self) -> dict[str, str]:
        if self.tags_result is None:
            raise SetupError("Ollama is not reachable")
        return self.tags_result


@pytest.fixture
def model_world(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeHub.cached = {}
    FakeOllamaClient.tags_result = {}
    monkeypatch.setattr(doctor, "HuggingFaceHub", FakeHub)
    monkeypatch.setattr(doctor, "OllamaClient", FakeOllamaClient)


def record(storage: PathResolver, revisions: dict[str, str]) -> None:
    with closing(connect(storage.db_path)) as conn:
        for key, revision in revisions.items():
            assert conn.execute("UPDATE models SET revision = ? WHERE model_key = ?", (revision, key)).rowcount == 1


def test_models_that_were_never_downloaded(model_world: None, settings: Settings, storage: PathResolver) -> None:
    rows = by_name(run_model_checks(settings, [CheckResult("Tesseract", "ok", "fine")]))
    assert len(rows) == 15 and all(name.startswith("Model ") for name in rows)
    assert rows["Model vad.silero"].status == "ok" and "bundled with the silero-vad package" in rows["Model vad.silero"].detail  # type: ignore[operator]
    assert (rows["Model ocr.surya"].status, rows["Model ocr.surya"].detail) == ("fail", "not downloaded yet")  
    assert (rows["Model query_lid.indiclid"].status, rows["Model query_lid.indiclid"].detail) == ("fail", "not downloaded yet")  
    assert rows["Model vlm.qwen3.6-35b-a3b"].status == "warn" and "--include-optional" in rows["Model vlm.qwen3.6-35b-a3b"].fix  # type: ignore[operator]
    for key in ("lid.whisper-large-v3", "asr.whisper-large-v3", "mt.indictrans2-indic-en", "embed.bge-m3", "vlm.qwen3.5-9b",
                "rerank.bge-reranker-v2-m3"):
        row = rows[f"Model {key}"]
        assert (row.status, row.detail) == ("fail", "not downloaded yet") and "wele setup models" in row.fix, key  # type: ignore[operator]
    assert "HF_TOKEN" in rows["Model asr.indicconformer-600m"].fix and "HF_TOKEN" not in rows["Model embed.bge-m3"].fix  # type: ignore[operator]
    assert rows["Model ocr.tesseract"].status == "ok"  # follows the Tesseract check


def test_the_tesseract_model_row_follows_the_tesseract_check(model_world: None, settings: Settings, storage: PathResolver) -> None:
    broken = CheckResult("Tesseract", "fail", "tesseract not found", "winget install UB-Mannheim.TesseractOCR")
    row = by_name(run_model_checks(settings, [broken]))["Model ocr.tesseract"]
    assert row.status == "fail" and "UB-Mannheim" in row.fix  # type: ignore[operator]
    assert by_name(run_model_checks(settings))["Model ocr.tesseract"].status == "warn"  # no system results to follow


def test_a_downloaded_model_is_ok_when_its_files_are_still_there(model_world: None, settings: Settings, storage: PathResolver) -> None:
    record(storage, {"embed.bge-m3": "a" * 40})
    FakeHub.cached = {"BAAI/bge-m3": "a" * 40}
    row = by_name(run_model_checks(settings))["Model embed.bge-m3"]
    assert row.status == "ok" and row.detail == "BAAI/bge-m3 @ aaaaaaaaaaaa"


def test_a_recorded_model_whose_files_are_gone_fails(model_world: None, settings: Settings, storage: PathResolver) -> None:
    record(storage, {"embed.bge-m3": "a" * 40})
    row = by_name(run_model_checks(settings))["Model embed.bge-m3"]  # the cache is empty
    assert row.status == "fail" and "not in the local cache" in row.detail and "wele setup models" in row.fix  # type: ignore[operator]
    FakeHub.cached = {"BAAI/bge-m3": "b" * 40}  # a different revision
    assert by_name(run_model_checks(settings))["Model embed.bge-m3"].status == "fail"


def test_a_recorded_custom_model_whose_files_are_gone_fails(model_world: None, settings: Settings, storage: PathResolver,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-12-01: Surya's files live under %LOCALAPPDATA%; a recorded revision is not proof they are there."""
    from wele.qa import indiclid
    from wele.vision import ocr

    record(storage, {"ocr.surya": "s" * 16, "query_lid.indiclid": "i" * 16})
    monkeypatch.setattr(ocr, "surya_complete", lambda: True)
    monkeypatch.setattr(indiclid, "indiclid_complete", lambda root=None: True)
    rows = by_name(run_model_checks(settings))
    assert rows["Model ocr.surya"].status == "ok" and rows["Model query_lid.indiclid"].status == "ok"
    monkeypatch.setattr(ocr, "surya_complete", lambda: False)
    monkeypatch.setattr(indiclid, "indiclid_complete", lambda root=None: False)
    rows = by_name(run_model_checks(settings))
    for key in ("ocr.surya", "query_lid.indiclid"):
        row = rows[f"Model {key}"]
        assert row.status == "fail" and "files are not on this PC" in row.detail and row.fix == f"wele setup models --only {key}"


def test_an_ollama_model_is_checked_against_ollamas_digest(model_world: None, settings: Settings, storage: PathResolver) -> None:
    record(storage, {"vlm.qwen3.5-9b": "c" * 64})
    FakeOllamaClient.tags_result = {"qwen3.5:9b": "c" * 64}
    assert by_name(run_model_checks(settings))["Model vlm.qwen3.5-9b"].status == "ok"
    FakeOllamaClient.tags_result = {"qwen3.5:9b": "d" * 64}  # re-pulled since
    assert by_name(run_model_checks(settings))["Model vlm.qwen3.5-9b"].status == "fail"
    FakeOllamaClient.tags_result = {}  # gone
    assert by_name(run_model_checks(settings))["Model vlm.qwen3.5-9b"].status == "fail"
    FakeOllamaClient.tags_result = None  # Ollama not running: the Ollama row already fails, so judge by the record
    assert by_name(run_model_checks(settings))["Model vlm.qwen3.5-9b"].status == "ok"


def test_a_hook_makes_a_pending_model_a_failure_not_a_warning(model_world: None, settings: Settings, storage: PathResolver) -> None:
    from wele import registry

    registry.register_download_hook("ocr.surya", lambda ctx: None)
    try:
        assert by_name(run_model_checks(settings))["Model ocr.surya"].status == "fail"
    finally:
        registry.clear_download_hooks()


def test_without_a_database_every_model_is_pending(model_world: None, tmp_path: Path) -> None:
    fresh = load_settings(env_file=None, data_root=tmp_path / "nothing-here")
    rows = run_model_checks(fresh)
    assert len(rows) == 15 and not fresh.data_root.exists(), "the doctor creates nothing"


def test_a_database_that_cannot_be_read_counts_as_empty(model_world: None, settings: Settings, storage: PathResolver) -> None:
    storage.db_path.write_bytes(b"this is not a database")
    assert all(r.status != "ok" for r in run_model_checks(settings) if r.check not in ("Model ocr.tesseract", "Model vad.silero"))


# Output -------------------------------------------------------------------------------------------------

def test_render_is_plain_ascii_with_fixes_only_where_needed() -> None:
    results = [CheckResult("Python", "ok", "3.12.10"), CheckResult("FFmpeg", "fail", "ffmpeg not found", "winget install Gyan.FFmpeg"),
               CheckResult("PyTorch", "warn", "not installed yet")]
    models = [CheckResult("Model embed.bge-m3", "fail", "not downloaded yet", "wele setup models")]
    text = render(results, models)
    assert text.isascii()
    assert "System" in text and "Models" in text
    lines = text.splitlines()
    assert "[ OK ] Python" in lines[3] and "[FAIL] FFmpeg" in lines[4] and "fix: winget install Gyan.FFmpeg" in lines[5]
    assert "fix:" not in lines[3] and sum("fix:" in line for line in lines) == 2
    assert lines[-1] == "1 ok, 1 warning(s), 2 failed"
    assert "System" not in render(results) and render(results).splitlines()[-1] == "1 ok, 1 warning(s), 1 failed"


def test_render_aligns_the_columns() -> None:
    lines = render([CheckResult("a", "ok", "x"), CheckResult("a much longer name", "ok", "y")]).splitlines()
    assert lines[2].index("x") == lines[3].index("y")


# The real machine ---------------------------------------------------------------------------------------

def test_the_doctor_runs_on_this_machine_and_always_prints_every_check(settings: Settings) -> None:
    results = run_checks(settings)  # no fakes: real programs, real loopback probes
    assert [r.check for r in results] == CHECK_NAMES
    assert all(r.status in ("ok", "warn", "fail") for r in results)
    assert all(r.fix for r in results if r.status == "fail"), "every failed check prints its fix"
    assert by_name(results)["Python"].status == "ok"
    assert by_name(results)["Data root"].status == "ok"
    assert render(results).isascii()


# The speech stack ----------------------------------------------------------------------------

@pytest.mark.parametrize("module, check", [("faster_whisper", "faster-whisper"), ("silero_vad", "Silero VAD"),
                                           ("transformers", "transformers"), ("onnxruntime", "ONNX Runtime"),
                                           ("soundfile", "soundfile"), ("torch", "PyTorch"), ("ctranslate2", "CTranslate2")])
def test_a_missing_speech_package_fails_with_the_fix(world: World, doctor_settings: Settings, monkeypatch: pytest.MonkeyPatch,
                                                     module: str, check: str) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == module else real(name, *a, **k))
    result = by_name(run_checks(doctor_settings))[check]
    assert (result.status, result.detail) == ("fail", "not installed") and "uv sync" in result.fix  # type: ignore[operator]


def test_onnx_runtime_without_cuda_is_a_warning(world: World, doctor_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime

    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"])
    result = by_name(run_checks(doctor_settings))["ONNX Runtime"]
    assert result.status == "warn" and "onnxruntime-gpu" in result.fix  # type: ignore[operator]


def test_an_old_faster_whisper_fails(world: World, doctor_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    real = doctor._package_version
    monkeypatch.setattr(doctor, "_package_version", lambda name: "1.0.3" if name == "faster-whisper" else real(name))
    result = by_name(run_checks(doctor_settings))["faster-whisper"]
    assert result.status == "fail" and "older than 1.1" in result.detail  # type: ignore[operator]


def test_onnx_runtime_whose_cuda_provider_cannot_load_fails(world: World, doctor_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_ort_cuda_probe", lambda: "its CUDA provider does not load (cublasLt64_13.dll is missing)")
    result = by_name(run_checks(doctor_settings))["ONNX Runtime"]
    assert result.status == "fail" and "cublasLt64_13" in result.detail and "CUDA 12" in result.fix  # type: ignore[operator]


def test_the_cuda_provider_of_the_installed_onnx_runtime_loads() -> None:
    import importlib.util

    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("onnxruntime is not installed")
    assert doctor._ort_cuda_probe() is None
