"""BGE-M3 dense and sparse embeddings (M5, WF-01 section 5, I2).

The checkpoint ``BAAI/bge-m3`` is an XLM-RoBERTa encoder plus ``sparse_linear.pt`` (a 1024 -> 1 linear layer).
This follows the model's reference implementation (FlagEmbedding ``BGEM3FlagModel``) without the package:

* **dense**: the hidden state of the first token (CLS), L2-normalized, 1024 floats;
* **sparse** (lexical weights): ``relu(sparse_linear(hidden))`` per token; for each token id the largest weight;
  the special tokens (CLS, EOS, PAD, UNK) are left out. Indices are vocabulary ids.

GPU: fp16, batches of 32, at most 1,024 tokens. Loads from the local cache only.
"""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger("wele.embedding")

EMBED_KEY = "embed.bge-m3"
DIM = 1024
BATCH = 32
MAX_TOKENS = 1024


@dataclass(frozen=True)
class Embedding:
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]

    def sparse(self) -> dict[str, list[Any]]:
        return {"indices": list(self.sparse_indices), "values": list(self.sparse_values)}


class Embedder(Protocol):
    model_ref: str

    def embed(self, texts: Sequence[str]) -> list[Embedding]: ...
    def close(self) -> None: ...


class BgeM3:
    def __init__(self, path: Path | str, model_ref: str, *, device: str, max_tokens: int = MAX_TOKENS) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.model_ref = model_ref
        self.max_tokens = max_tokens
        self._lock = threading.Lock()
        root = Path(path)
        self.tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        model = AutoModel.from_pretrained(str(root), local_files_only=True, dtype=dtype, add_pooling_layer=False)
        sparse = torch.nn.Linear(model.config.hidden_size, 1)
        sparse.load_state_dict(torch.load(root / "sparse_linear.pt", map_location="cpu", weights_only=True))
        self.model = model.to(device).eval()
        self.sparse_linear = sparse.to(device=device, dtype=dtype).eval()
        self.device = device
        self._skip = {i for i in (self.tokenizer.cls_token_id, self.tokenizer.eos_token_id, self.tokenizer.pad_token_id,
                                  self.tokenizer.unk_token_id) if i is not None}
        log.info("Loaded %s on %s", model_ref, device)

    def embed(self, texts: Sequence[str]) -> list[Embedding]:
        import torch

        if not texts:
            return []
        with self._lock, torch.inference_mode():
            batch = self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt")
            batch = {k: v.to(self.device) for k, v in batch.items()}
            hidden = self.model(**batch, return_dict=True).last_hidden_state
            dense = torch.nn.functional.normalize(hidden[:, 0].float(), dim=-1).cpu().tolist()
            weights = torch.relu(self.sparse_linear(hidden)).squeeze(-1).float().cpu().tolist()
            ids = batch["input_ids"].cpu().tolist()
            mask = batch["attention_mask"].cpu().tolist()
        out: list[Embedding] = []
        for row_dense, row_ids, row_w, row_mask in zip(dense, ids, weights, mask):
            lexical: dict[int, float] = {}
            for token, weight, keep in zip(row_ids, row_w, row_mask):
                if not keep or token in self._skip or weight <= 0:
                    continue
                if weight > lexical.get(token, 0.0):
                    lexical[token] = weight
            indices = sorted(lexical)
            out.append(Embedding(row_dense, indices, [round(lexical[i], 6) for i in indices]))
        return out

    def close(self) -> None:
        self.model = None  # type: ignore[assignment]
        self.sparse_linear = None  # type: ignore[assignment]
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def batches_by_length(texts: Sequence[str], size: int) -> list[list[int]]:
    """Indexes of ``texts`` in batches of ``size``, longest first, so each batch pads to similar lengths."""
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    return [order[i:i + size] for i in range(0, len(order), size)]
