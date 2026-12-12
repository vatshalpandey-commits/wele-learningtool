"""GPU telemetry for a stage (I8, WF-06 section 5).

NVML is sampled every 2 s while a GPU stage runs. The stage's peak VRAM, maximum temperature and throttle
reasons go into ``job_stages``. Throttling for more than 60 s inside one stage raises a warning event.
The sampler is an interface so the tests drive it with a fake; the real one needs ``nvidia-ml-py`` and an
NVIDIA driver and reports ``None`` when either is missing.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

log = logging.getLogger("wele.telemetry")

SAMPLE_INTERVAL_S = 2.0
THROTTLE_WARNING_AFTER_S = 60.0
THROTTLE_WARNING = "GPU is thermal-throttling; plug in or switch to performance mode"


@dataclass(frozen=True)
class GpuSample:
    vram_used_mb: int
    vram_total_mb: int
    temperature_c: float | None
    throttle_reasons: tuple[str, ...] = ()  # everything NVML reports as limiting the clocks
    throttled: bool = False  # thermal slowdown, hardware slowdown or power brake (a plain power cap is normal under load)

    @property
    def vram_free_mb(self) -> int:
        return self.vram_total_mb - self.vram_used_mb


class GpuSampler(Protocol):
    def sample(self) -> GpuSample | None: ...


# nvml clocks-throttle-reason bits
_REASONS = {0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown", 0x80: "hw_power_brake"}
_THROTTLING = {0x8, 0x20, 0x40, 0x80}


class NvmlSampler:
    """The first NVIDIA GPU, through NVML (the library that ``nvidia-smi`` itself uses)."""

    def __init__(self) -> None:
        self._nvml: Any = None  # pynvml once loaded
        self._handle = None
        self._tried = False
        self._lock = threading.Lock()

    def _ready(self) -> bool:
        with self._lock:
            if not self._tried:
                self._tried = True
                try:
                    import pynvml

                    pynvml.nvmlInit()
                    self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                    self._nvml = pynvml
                except Exception as error:  # no driver, no GPU, library missing
                    log.info("NVML is not available: %s", error)
            return self._handle is not None

    def sample(self) -> GpuSample | None:
        if not self._ready():
            return None
        nvml, handle = self._nvml, self._handle
        try:
            memory = nvml.nvmlDeviceGetMemoryInfo(handle)  # type: ignore[union-attr]
            try:
                temperature: float | None = float(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))  # type: ignore[union-attr]
            except Exception:
                temperature = None
            try:
                bits = int(nvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle))  # type: ignore[union-attr]
            except Exception:
                bits = 0
        except Exception as error:
            log.warning("NVML sample failed: %s", error)
            return None
        reasons = tuple(name for bit, name in _REASONS.items() if bits & bit)
        return GpuSample(int(memory.used // (1024 * 1024)), int(memory.total // (1024 * 1024)), temperature, reasons,
                         any(bits & bit for bit in _THROTTLING))


@dataclass
class TelemetrySummary:
    peak_vram_mb: int | None = None
    temp_max_c: float | None = None
    throttled: bool = False
    throttled_s: float = 0.0
    reasons: set[str] = field(default_factory=set)

    @property
    def reasons_text(self) -> str | None:
        return ",".join(sorted(self.reasons)) or None


class StageTelemetry:
    """Samples in a background thread while a GPU stage runs. ``with StageTelemetry(sampler) as t: ...``; then ``t.summary``."""

    def __init__(self, sampler: GpuSampler | None, *, interval_s: float = SAMPLE_INTERVAL_S,
                 on_throttle_warning: Callable[[], None] | None = None,
                 warn_after_s: float = THROTTLE_WARNING_AFTER_S) -> None:
        self.sampler, self.interval_s, self.warn_after_s = sampler, interval_s, warn_after_s
        self.summary = TelemetrySummary()
        self._on_warning = on_throttle_warning
        self._warned = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-telemetry", daemon=True)

    def __enter__(self) -> StageTelemetry:
        if self.sampler is not None:
            self._take()
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)
        if self.sampler is not None:
            self._take(final=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._take()

    def _take(self, *, final: bool = False) -> None:
        try:
            sample = self.sampler.sample() if self.sampler else None
        except Exception:
            log.exception("GPU sampling failed")
            return
        if sample is None:
            return
        s = self.summary
        s.peak_vram_mb = max(s.peak_vram_mb or 0, sample.vram_used_mb)
        if sample.temperature_c is not None:
            s.temp_max_c = max(s.temp_max_c or sample.temperature_c, sample.temperature_c)
        s.reasons.update(sample.throttle_reasons)
        if sample.throttled:
            s.throttled = True
            if not final:
                s.throttled_s += self.interval_s
            if s.throttled_s > self.warn_after_s and not self._warned:
                self._warned = True
                log.warning(THROTTLE_WARNING)
                if self._on_warning:
                    self._on_warning()
