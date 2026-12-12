"""The CPU model lifecycle of the API process (WF-04 section 10).

Every CPU model (BGE-M3, the reranker, IndicTrans2 in each direction, IndicLID, the voice Whisper, IndicConformer,
Silero VAD) is wrapped in an :class:`IdleModel`: loaded the first time it is needed and unloaded after ten minutes
without use. A :class:`CpuModelRegistry` collects the wrappers so ``GET /health`` can list what is loaded.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Generic, TypeVar

log = logging.getLogger("wele.cpu_models")

IDLE_UNLOAD_S = 600.0
T = TypeVar("T")


class ModelUnavailable(Exception):
    """A CPU model is not in the local cache or failed to load (``E_MODEL_LOAD``)."""


class CpuModelRegistry:
    """The models the API process may hold. Names are the registry model keys."""

    def __init__(self) -> None:
        self._models: list[IdleModel] = []
        self._lock = threading.Lock()

    def add(self, model: IdleModel) -> None:
        with self._lock:
            self._models.append(model)

    def loaded(self) -> list[str]:
        with self._lock:
            return sorted({m.name for m in self._models if m.loaded})

    def unload_all(self) -> None:
        with self._lock:
            models = list(self._models)
        for model in models:
            model.unload()


class IdleModel(Generic[T]):
    """A model loaded on first use and unloaded after ``idle_s`` without use.

    ``get()`` hands the model out and restarts the idle time. ``use()`` also holds it for the length of a block: while
    any block is running the idle time is stopped, and an :meth:`unload` (the API stopping, or the registry) waits for
    the last block to end, so a model is never closed under a request that is using it."""

    def __init__(self, name: str, loader: Callable[[], T], idle_s: float = IDLE_UNLOAD_S,
                 registry: CpuModelRegistry | None = None) -> None:
        self.name, self._loader, self.idle_s = name, loader, idle_s
        self._model: T | None = None
        self._lock = threading.RLock()
        self._timer: threading.Timer | None = None
        self._users = 0
        self._unload_pending = False
        if registry is not None:
            registry.add(self)

    def _load(self) -> T:
        if self._model is None:
            try:
                self._model = self._loader()
            except ModelUnavailable:
                raise
            except Exception as error:
                raise ModelUnavailable(f"{self.name} could not be loaded: {type(error).__name__}: {error}"[:300]) from None
        return self._model

    def get(self) -> T:
        with self._lock:
            model = self._load()
            if not self._users:
                self._arm()
            return model

    @contextmanager
    def use(self) -> Iterator[T]:
        """The model, kept loaded until the block ends."""
        with self._lock:
            model = self._load()
            self._users += 1
            self._cancel_timer()
        closing: T | None = None
        try:
            yield model
        finally:
            with self._lock:
                self._users -= 1
                if not self._users:
                    if self._unload_pending:
                        closing = self._take()
                    else:
                        self._arm()
            if closing is not None:
                self._close(closing)

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _arm(self) -> None:
        self._cancel_timer()
        timer = threading.Timer(self.idle_s, lambda: self._idle(timer))
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _idle(self, timer: threading.Timer) -> None:
        with self._lock:
            if timer is not self._timer or self._users:
                return  # used again since this timer started
            self._timer = None
            model = self._take()
        if model is not None:
            self._close(model)

    def _take(self) -> T | None:
        model, self._model = self._model, None
        self._unload_pending = False
        return model

    def _close(self, model: T) -> None:
        try:
            close = getattr(model, "close", None)
            if close is not None:
                close()
        except Exception:
            log.exception("Unloading %s failed", self.name)
        log.info("Unloaded %s", self.name)

    def unload(self) -> None:
        """Unload now, or, while a ``use()`` block is running, as soon as the last one ends."""
        with self._lock:
            self._cancel_timer()
            if self._users:
                self._unload_pending = True
                return
            model = self._take()
        if model is not None:
            self._close(model)

    @property
    def loaded(self) -> bool:
        return self._model is not None
