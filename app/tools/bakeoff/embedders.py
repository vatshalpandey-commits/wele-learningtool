"""Dense-only embedding candidates of WF-07 section 2: multilingual-e5-large-instruct and Qwen3-Embedding-0.6B.

Both are loaded from the local Hugging Face cache only (``local_files_only``). They are not part of the product stack,
so they are never downloaded by ``wele setup models``: ask before fetching them. They produce ``Embedding`` objects
with an empty sparse part, so the bake-off treats every candidate the same way.
"""

from __future__ import annotations

import gc
import threading
from collections.abc import Sequence
from pathlib import Path

from wele.embedding.bge_m3 import Embedding

TASK = "Given a question about a video lecture, retrieve the transcript or slide passage that answers it"
BATCH = 16
MAX_TOKENS = 512


class CandidateMissing(Exception):
    pass


def snapshot(model_id: str) -> Path:
    try:
        import huggingface_hub

        return Path(huggingface_hub.snapshot_download(model_id, local_files_only=True))
    except Exception:
        raise CandidateMissing(f"{model_id} is not in the local model cache. It is a bake-off candidate, not part of the "
                               "product stack: ask before downloading it (`hf download " + model_id + "`).") from None


class DenseEmbedder:
    model_ref: str

    def __init__(self, model_id: str, *, pooling: str, device: str) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        path = snapshot(model_id)
        self.model_ref = f"{model_id}@{path.name}"
        self.pooling, self.device = pooling, device
        self._lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                                       padding_side="left" if pooling == "last" else "right")
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(str(path), local_files_only=True, dtype=dtype).to(device).eval()

    def _encode(self, texts: Sequence[str]) -> list[Embedding]:
        import torch

        out: list[Embedding] = []
        with self._lock, torch.inference_mode():
            for i in range(0, len(texts), BATCH):
                batch = self.tokenizer(list(texts[i:i + BATCH]), padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
                batch = {k: v.to(self.device) for k, v in batch.items()}
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"]
                if self.pooling == "last":  # left padding: the last position is the last token
                    pooled = hidden[:, -1]
                else:  # mean over the real tokens
                    pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                vectors = torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().tolist()
                out.extend(Embedding(v, [], []) for v in vectors)
        return out

    def embed(self, texts: Sequence[str]) -> list[Embedding]:
        """Passages: embedded as they are."""
        return self._encode(texts)

    def embed_queries(self, texts: Sequence[str]) -> list[Embedding]:
        return self._encode([f"Instruct: {TASK}\nQuery: {t}" for t in texts])

    def close(self) -> None:
        self.model = None  # type: ignore[assignment]
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
