"""Ollama models WeLe did not load (WF-06 section 4, ``foreign_models_policy``).

Before a job's first GPU stage the worker asks Ollama which models are loaded and finds any WeLe did not
load itself, for example ``qwen3.6:35b-a3b-coding`` kept warm by a coding agent. Then, by the setting:

* ``evict`` (default): unload them and log "Unloaded <model> to free <n> GB". This interrupts the other tool; it
  reloads its model on its next request.
* ``wait``: wait until enough VRAM is free (Ollama unloads an idle model after its keep-alive, 5 minutes by default).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from wele.worker.telemetry import GpuSampler

log = logging.getLogger("wele.foreign_models")

NEEDED_FREE_MB = 9 * 1024  # the vision model (about 9 GB with its context) next to the worker's own model


@dataclass(frozen=True)
class LoadedModel:
    name: str
    vram_bytes: int


class ForeignModels:
    def __init__(
        self,
        client: httpx.Client,
        base_url: str,
        *,
        own_models: Callable[[], set[str]],
        policy: Callable[[], str],
        sampler: GpuSampler | None = None,
        timeout_s: float = 600.0,
        poll_s: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client, self._base = client, base_url.rstrip("/")
        self._own, self._policy, self._sampler = own_models, policy, sampler
        self._timeout, self._poll, self._sleep = timeout_s, poll_s, sleep

    def loaded(self) -> list[LoadedModel]:
        response = self._client.get(f"{self._base}/api/ps", timeout=3.0)
        response.raise_for_status()
        return [LoadedModel(str(m.get("name") or m.get("model")), int(m.get("size_vram") or 0)) for m in response.json().get("models", [])]

    def foreign(self) -> list[LoadedModel]:
        own = self._own()
        return [m for m in self.loaded() if m.name not in own]

    def unload(self, model: LoadedModel) -> None:
        response = self._client.post(f"{self._base}/api/generate", json={"model": model.name, "keep_alive": 0}, timeout=30.0)
        response.raise_for_status()
        log.info("Unloaded %s to free %.1f GB", model.name, model.vram_bytes / 1e9)

    def enough_vram(self) -> bool:
        sample = self._sampler.sample() if self._sampler else None
        return sample is not None and sample.vram_free_mb >= NEEDED_FREE_MB

    def prepare(self, on_waiting: Callable[[list[str]], None] | None = None) -> list[str]:
        """Make room before the first GPU stage. Returns the names that were unloaded. Raises ``TimeoutError`` if
        ``wait`` ran out of time. Ollama being down is not an error here: nothing to evict."""
        try:
            foreign = self.foreign()
        except httpx.HTTPError as error:
            log.info("Could not ask Ollama which models are loaded: %s", error)
            return []
        if not foreign:
            return []
        if self._policy() == "wait":
            if on_waiting:
                on_waiting([m.name for m in foreign])
            deadline = time.monotonic() + self._timeout
            while foreign and not self.enough_vram():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Other Ollama models ({', '.join(m.name for m in foreign)}) still hold the GPU")
                self._sleep(self._poll)
                try:
                    foreign = self.foreign()
                except httpx.HTTPError:
                    break
            return []
        unloaded = []
        for model in foreign:
            self.unload(model)
            unloaded.append(model.name)
        return unloaded
