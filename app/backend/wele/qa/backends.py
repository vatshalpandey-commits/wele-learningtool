"""What answering needs from the outside world, behind one object the tests replace (``ApiState.qa_backends``).

The API process holds its CPU models (WF-04 section 10): BGE-M3 for query vectors, IndicTrans2 in each direction
for questions, answers and chapters, and the reranker. Each loads on first use and unloads after 10 minutes idle.
The LLM runs in the local Ollama on the GPU, always under the GPU lease (the caller takes it).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any, Protocol

import httpx

from wele.cpu_models import CpuModelRegistry, IdleModel, ModelUnavailable
from wele.embedding.bge_m3 import EMBED_KEY, BgeM3, Embedder
from wele.qa.language import EnglishOnlyLid, QueryLid
from wele.qa.llm import REQUEST_TIMEOUT_S, LlmClient, OllamaChat
from wele.retrieval.rerank import RERANK_KEY, BgeReranker, Reranker
from wele.vectordb.qdrant import QdrantClient

__all__ = ["ModelUnavailable", "IdleModel", "QaBackends", "DefaultQaBackends"]

log = logging.getLogger("wele.qa")

LID_KEY = "query_lid.indiclid"

class QaBackends(Protocol):
    def embedder(self) -> Embedder: ...
    def translate(self, sentences: Sequence[str], src: str, tgt: str) -> list[str | None]: ...
    def reranker(self) -> Reranker: ...
    def qdrant(self) -> QdrantClient: ...
    def llm(self) -> LlmClient: ...
    def lid(self) -> QueryLid: ...
    def close(self) -> None: ...


def _resolve(model_key: str, settings: Any) -> Any:
    from wele.asr.engines import ModelMissing, resolve_local

    try:
        return resolve_local(model_key, settings)
    except ModelMissing as error:
        raise ModelUnavailable(str(error)) from None


class DefaultQaBackends:
    def __init__(self, settings: Any, guard: Any = None, registry: CpuModelRegistry | None = None) -> None:
        self.settings, self.guard = settings, guard
        self.registry = registry
        self._embedder: IdleModel[Embedder] = IdleModel(EMBED_KEY, self._load_embedder, registry=registry)
        self._reranker: IdleModel[Reranker] = IdleModel(RERANK_KEY, self._load_reranker, registry=registry)
        self._lid: IdleModel[QueryLid] = IdleModel(LID_KEY, self._load_lid, registry=registry)
        self._translators: dict[str, IdleModel[Any]] = {}
        self._lock = threading.Lock()
        self._lid_warned = False

    def _http(self, component: str, timeout: float) -> httpx.Client:
        if self.guard is not None:
            return self.guard.http_client(component, timeout=timeout)  # type: ignore[no-any-return]
        return httpx.Client(trust_env=False, timeout=timeout)

    def _load_embedder(self) -> Embedder:
        model = _resolve(EMBED_KEY, self.settings)
        return BgeM3(model.path, model.ref, device="cpu")

    def _load_reranker(self) -> Reranker:
        model = _resolve(RERANK_KEY, self.settings)
        return BgeReranker(model.path, model.ref, device="cpu")

    def embedder(self) -> Embedder:
        self._embedder.get()  # loads it now, so a missing model fails here as before
        return _Held(self._embedder)  # type: ignore[return-value]

    def reranker(self) -> Reranker:
        self._reranker.get()
        return _Held(self._reranker)  # type: ignore[return-value]

    def _translator(self, src: str, tgt: str) -> IdleModel[Any]:
        from wele.multilingual import translation as mt

        key = mt.model_key(src, tgt)
        with self._lock:
            if key not in self._translators:
                def load(key: str = key) -> Any:
                    model = _resolve(key, self.settings)
                    return _ClosingTranslator(mt.Translator(mt.IndicTrans2Engine(model.path, model.ref, device="cpu"), batch_size=8))
                self._translators[key] = IdleModel(key, load, registry=self.registry)
            return self._translators[key]

    def translate(self, sentences: Sequence[str], src: str, tgt: str) -> list[str | None]:
        # Held for the whole translation: closing the backends (the API stopping) waits for it to finish.
        with self._translator(src, tgt).use() as translator:
            return [r.text if r.ok else None for r in translator.translator.translate(list(sentences), src, tgt)]

    def qdrant(self) -> QdrantClient:
        return QdrantClient(self._http("qdrant", 30.0), self.settings.qdrant_url, timeout_s=30.0)

    def llm(self) -> LlmClient:
        return OllamaChat(self._http("ollama", REQUEST_TIMEOUT_S), self.settings.ollama_url)

    def _load_lid(self) -> QueryLid:
        from wele.qa.indiclid import IndicLid, ftr_path

        if not ftr_path().is_file():
            raise ModelUnavailable("IndicLID is not downloaded. Run `wele setup models --only query_lid.indiclid`.")
        return IndicLid()

    def lid(self) -> QueryLid:
        """IndicLID, or "Latin is English" while it is not downloaded (a question typed in Latin letters is then used as typed)."""
        try:
            self._lid.get()
            return _Held(self._lid)  # type: ignore[return-value]
        except ModelUnavailable as error:
            if not self._lid_warned:
                self._lid_warned = True
                log.warning("%s Questions in Latin letters are treated as English.", error)
            return EnglishOnlyLid()

    def close(self) -> None:
        holders: list[IdleModel[Any]] = [self._embedder, self._reranker, self._lid, *self._translators.values()]
        for holder in holders:
            holder.unload()


class _Held:
    """A CPU model handed out without letting it be unloaded during a call: each method call holds it with
    ``IdleModel.use()``, so closing the backends (the API stopping) waits for an embedding, a reranking or a language
    check in progress instead of closing the model under it."""

    def __init__(self, holder: IdleModel[Any]) -> None:
        self._holder = holder

    def __getattr__(self, name: str) -> Any:
        with self._holder.use() as model:
            value = getattr(model, name)
        if not callable(value):
            return value

        def call(*args: Any, **kwargs: Any) -> Any:
            with self._holder.use() as model:
                return getattr(model, name)(*args, **kwargs)

        return call


class _ClosingTranslator:
    def __init__(self, translator: Any) -> None:
        self.translator = translator

    def close(self) -> None:
        self.translator.engine.close()
