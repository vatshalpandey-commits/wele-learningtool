"""The CPU model lifecycle: load on first use, unload after the idle time, listed for ``/health``."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest

from wele.cpu_models import CpuModelRegistry, IdleModel, ModelUnavailable
from wele.qa.backends import DefaultQaBackends


class Model:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def wait_until(check: Any, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return False


def test_a_model_loads_on_first_use_and_unloads_when_idle() -> None:
    registry, made = CpuModelRegistry(), []
    holder = IdleModel("embed.bge-m3", lambda: made.append(Model()) or made[-1], idle_s=0.25, registry=registry)
    assert not holder.loaded and registry.loaded() == []  # nothing is loaded before it is needed
    first = holder.get()
    assert holder.get() is first and len(made) == 1 and registry.loaded() == ["embed.bge-m3"]
    assert wait_until(lambda: not holder.loaded) and first.closed and registry.loaded() == []
    assert holder.get() is not first and len(made) == 2  # the next use loads it again


def test_use_keeps_a_model_loaded() -> None:
    holder = IdleModel("m", Model, idle_s=0.4)
    model = holder.get()
    for _ in range(4):
        time.sleep(0.2)
        assert holder.get() is model  # each use restarts the idle time
    holder.unload()
    assert model.closed


def test_a_failing_loader_is_model_unavailable_and_loads_nothing() -> None:
    def broken() -> Model:
        raise OSError("disk read error")

    holder = IdleModel("rerank.bge-reranker-v2-m3", broken)
    with pytest.raises(ModelUnavailable, match="OSError"):
        holder.get()
    assert not holder.loaded


def test_the_registry_lists_loaded_models_once_by_name_and_can_unload_all() -> None:
    registry = CpuModelRegistry()
    a = IdleModel("a", Model, registry=registry)
    b = IdleModel("b", Model, registry=registry)
    IdleModel("c", Model, registry=registry)
    a.get(), b.get()
    assert registry.loaded() == ["a", "b"]
    registry.unload_all()
    assert registry.loaded() == []


def test_the_qa_backends_register_every_cpu_model(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = CpuModelRegistry()
    backends = DefaultQaBackends(object(), None, registry)
    monkeypatch.setattr(backends, "_load_embedder", lambda: Model())
    backends._embedder = IdleModel("embed.bge-m3", backends._load_embedder, idle_s=0.25, registry=registry)
    backends.embedder()
    assert registry.loaded() == ["embed.bge-m3"]
    assert wait_until(lambda: registry.loaded() == [])  # unloaded after the idle time
    backends.embedder()
    backends.close()
    assert registry.loaded() == []


# A model in use is never unloaded under its user (2026-11-13) ----------------------------------------------------

def test_a_model_in_use_is_unloaded_only_when_its_last_user_is_done() -> None:
    holder = IdleModel("m", Model)
    with holder.use() as model:
        with holder.use() as same:
            assert same is model
            holder.unload()  # shutdown, or the registry, while two requests use it
            assert holder.loaded and not model.closed
        assert holder.loaded and not model.closed
    assert not holder.loaded and model.closed
    with holder.use() as again:
        assert again is not model  # the next use loads it again


def test_the_idle_time_does_not_run_while_a_model_is_in_use() -> None:
    holder = IdleModel("m", Model, idle_s=0.2)
    with holder.use() as model:
        time.sleep(0.5)  # longer than the idle time
        assert holder.loaded and not model.closed
    assert holder.loaded  # the idle time starts again when the use ends
    assert wait_until(lambda: not holder.loaded) and model.closed


class SlowEngine:
    """Behaves like ``IndicTrans2Engine`` for this race: ``close()`` drops the model ``generate()`` reads."""

    model_ref = "mt.indictrans2-en-indic@fake"
    started = threading.Event()
    release = threading.Event()

    def __init__(self, path: Any, model_ref: str, *, device: str) -> None:
        self.model: object | None = object()

    def generate(self, inputs: Sequence[str], *, src: str, tgt: str, beam: int, max_tokens: int) -> list[str]:
        SlowEngine.started.set()
        assert SlowEngine.release.wait(5)
        if self.model is None:
            raise AttributeError("'NoneType' object has no attribute 'parameters'")
        return ["यह सीखने की दर है।" for _ in inputs]

    def close(self) -> None:
        self.model = None


def test_closing_the_qa_backends_waits_for_a_translation_in_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """The full test run of 2026-11-13: the API stopped (``QaService.stop`` closes the backends) while an answer was
    being translated to Hindi; the translator's model became None under it and the translation raised AttributeError."""
    from wele.multilingual import translation as mt
    from wele.qa import backends as qa_backends

    SlowEngine.started.clear()
    SlowEngine.release.clear()
    monkeypatch.setattr(mt, "IndicTrans2Engine", SlowEngine)
    monkeypatch.setattr(qa_backends, "_resolve", lambda key, settings: SimpleNamespace(path=None, ref=f"{key}@fake"))
    registry = CpuModelRegistry()
    backends = DefaultQaBackends(object(), None, registry)
    out: list[Any] = []
    errors: list[BaseException] = []

    def translate() -> None:
        try:
            out.append(backends.translate(["This is the learning rate."], "en", "hi"))
        except BaseException as error:  # noqa: BLE001  (reported by the assertions below)
            errors.append(error)

    user = threading.Thread(target=translate)
    user.start()
    assert SlowEngine.started.wait(5)
    closer = threading.Thread(target=backends.close)
    closer.start()
    closer.join(0.3)
    assert registry.loaded() == [mt.EN_INDIC_KEY]  # still loaded: a translation is using it
    SlowEngine.release.set()
    user.join(5)
    closer.join(5)
    assert not errors, errors
    assert out == [["यह सीखने की दर है।"]]
    assert registry.loaded() == []  # unloaded as soon as the translation finished


def test_closing_the_qa_backends_waits_for_an_embedding_in_progress() -> None:
    """The same race for the models handed out by ``embedder()``, ``reranker()`` and ``lid()``: a search was embedding
    the question when the API stopped."""
    started, release = threading.Event(), threading.Event()

    class SlowEmbedder(Model):
        model_ref = "embed.bge-m3@fake"

        def encode(self, texts: list[str]) -> list[int]:
            started.set()
            assert release.wait(5)
            if self.closed:
                raise AttributeError("'NoneType' object has no attribute 'encode'")
            return [len(t) for t in texts]

    registry = CpuModelRegistry()
    backends = DefaultQaBackends(object(), None, registry)
    backends._embedder = IdleModel("embed.bge-m3", SlowEmbedder, registry=registry)
    embedder = backends.embedder()
    assert embedder.model_ref == "embed.bge-m3@fake"  # attributes read through
    out: list[Any] = []
    user = threading.Thread(target=lambda: out.append(embedder.encode(["what is the learning rate"])))  # type: ignore[attr-defined]
    user.start()
    assert started.wait(5)
    backends.close()  # returns at once; the unload waits for the embedding
    assert "embed.bge-m3" in registry.loaded()
    release.set()
    user.join(5)
    assert out == [[25]] and registry.loaded() == []
