"""Multilingual reranking (I16, WF-04 section 4) with ``BAAI/bge-reranker-v2-m3`` on the CPU.

Only when the ``rerank_enabled`` setting is on, and only for hybrid plans. The top 40 fused candidates are scored
once against the original-language question and once against its English pivot; each keeps the better score. The
top-k is cut after reranking, and PRIMARY and range records are never reranked away (the caller keeps them).

The checkpoint is an XLM-RoBERTa cross-encoder with one output logit. It loads from the local cache only.
"""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

log = logging.getLogger("wele.retrieval")

RERANK_KEY = "rerank.bge-reranker-v2-m3"
MAX_TOKENS = 512
BATCH = 16


class Reranker(Protocol):
    model_ref: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...
    def close(self) -> None: ...


class BgeReranker:
    def __init__(self, path: Path | str, model_ref: str, *, device: str = "cpu", max_tokens: int = MAX_TOKENS) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_ref = model_ref
        self.max_tokens = max_tokens
        self.device = device
        self._lock = threading.Lock()
        root = str(path)
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(root, local_files_only=True, dtype=torch.float32)
        self.model = model.to(device).eval()
        log.info("Loaded %s on %s", model_ref, device)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        import torch

        out: list[float] = []
        with self._lock, torch.inference_mode():
            for i in range(0, len(passages), BATCH):
                pairs = [[query, p] for p in passages[i:i + BATCH]]
                batch = self.tokenizer(pairs, padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt")
                batch = {k: v.to(self.device) for k, v in batch.items()}
                logits = self.model(**batch, return_dict=True).logits.view(-1).float()
                out.extend(torch.sigmoid(logits).cpu().tolist())
        return out

    def close(self) -> None:
        self.model = None  # type: ignore[assignment]
        gc.collect()


def rerank_scores(reranker: Reranker, question: str, question_en: str | None, passages_orig: Sequence[str],
                  passages_en: Sequence[str | None]) -> list[float]:
    """The better of the original-language and the English-pivot score for each passage."""
    scores = reranker.score(question, list(passages_orig))
    if question_en and question_en != question:
        idx = [i for i, p in enumerate(passages_en) if p]
        en_scores = reranker.score(question_en, [passages_en[i] or "" for i in idx]) if idx else []
        for i, s in zip(idx, en_scores):
            scores[i] = max(scores[i], s)
    return scores
