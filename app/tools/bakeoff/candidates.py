"""The candidates of WF-07 section 2, and the swap rules of section 4."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Targets from ACCEPTANCE_CRITERIA.md (AC-4, AC-5) and the swap thresholds of WF-07 section 4 / I16.
AC4_TARGETS = {"en": ("wer", 0.10), "hi": ("wer", 0.20), "ta": ("cer", 0.12), "ml": ("cer", 0.15)}
AC5_RECALL = 0.80
SWAP_ERROR_IMPROVEMENT = 0.10  # ASR/OCR: at least 10 % relative
SWAP_RECALL_GAIN = 0.05  # embeddings: Recall@5 gain ...
SWAP_PAIR_LOSS = 0.03  # ... without losing more than this on any language pair
RERANK_MRR_GAIN = 0.03


@dataclass(frozen=True)
class Candidate:
    id: str
    kind: str  # asr | ocr | embed | rerank | qa
    decision: str  # the decision it competes in, e.g. "asr:hi"
    label: str
    baseline: bool = False
    params: dict[str, Any] = field(default_factory=dict)


def _asr(language: str, challengers: tuple[str, ...]) -> list[Candidate]:
    options = {
        "indic-rnnt": Candidate("indic-rnnt", "asr", "", "IndicConformer-600M (RNNT)", params={"engine": "indic", "decoder": "rnnt"}),
        "indic-ctc": Candidate("indic-ctc", "asr", "", "IndicConformer-600M (CTC)", params={"engine": "indic", "decoder": "ctc"}),
        "whisper-large-v3": Candidate("whisper-large-v3", "asr", "", "faster-whisper large-v3",
                                      params={"engine": "whisper"}),
    }
    base = "whisper-large-v3" if language == "en" else "indic-rnnt"
    ids = (base, *challengers)
    return [Candidate(options[i].id, "asr", f"asr:{language}", options[i].label, baseline=(i == base), params=options[i].params)
            for i in ids]


def catalogue() -> list[Candidate]:
    """Every candidate, with the baseline of each decision marked. ``en`` has no challenger: Whisper is the only English
    engine, and its row exists so that AC-4 is scored."""
    out: list[Candidate] = []
    out += _asr("en", ())
    out += _asr("hi", ("whisper-large-v3", "indic-ctc"))
    out += _asr("ta", ("indic-ctc",))
    out += _asr("ml", ("indic-ctc",))
    out += _asr("mixed", ("whisper-large-v3", "indic-ctc"))
    for script in ("latin", "devanagari", "tamil"):
        out.append(Candidate("surya", "ocr", f"ocr:{script}", "Surya", baseline=True, params={"engine": "surya"}))
    out.append(Candidate("surya", "ocr", "ocr:malayalam", "Surya", baseline=True, params={"engine": "surya"}))
    out.append(Candidate("tesseract-mal", "ocr", "ocr:malayalam", "Tesseract mal", params={"engine": "tesseract", "langs": "mal"}))
    out += [
        Candidate("bge-m3-hybrid", "embed", "embed", "BGE-M3 dense + sparse, with pivot", baseline=True,
                  params={"model": "embed.bge-m3", "legs": ["dense_orig", "sparse_orig", "dense_en", "sparse_en"]}),
        Candidate("bge-m3-dense", "embed", "embed", "BGE-M3 dense only", params={"model": "embed.bge-m3", "legs": ["dense_orig", "dense_en"]}),
        Candidate("e5-large-instruct", "embed", "embed", "multilingual-e5-large-instruct",
                  params={"model_id": "intfloat/multilingual-e5-large-instruct", "pooling": "mean", "legs": ["dense_orig", "dense_en"]}),
        Candidate("qwen3-embedding-0.6b", "embed", "embed", "Qwen3-Embedding-0.6B (dense only, no I2)",
                  params={"model_id": "Qwen/Qwen3-Embedding-0.6B", "pooling": "last", "legs": ["dense_orig", "dense_en"]}),
        Candidate("rerank-off", "rerank", "rerank", "Reranking off", baseline=True, params={"rerank": False}),
        Candidate("rerank-on", "rerank", "rerank", "bge-reranker-v2-m3 on", params={"rerank": True}),
        Candidate("qwen3.5-9b", "qa", "qa", "qwen3.5:9b", baseline=True, params={"ollama_model": "qwen3.5:9b"}),
        Candidate("gemma4-12b", "qa", "qa", "gemma4:12b", params={"ollama_model": "gemma4:12b"}),
    ]
    return out


def swap_for_error(baseline: float | None, challenger: float | None) -> tuple[bool, float | None]:
    """ASR/OCR rule: the challenger replaces the baseline when its error rate is at least 10 % lower (relative)."""
    from bakeoff.metrics import relative_improvement

    gain = relative_improvement(baseline, challenger)
    return (gain is not None and gain >= SWAP_ERROR_IMPROVEMENT), gain


def swap_for_embedding(base_recall: float | None, cand_recall: float | None, base_pairs: dict[str, float | None],
                       cand_pairs: dict[str, float | None]) -> tuple[bool, str]:
    """Embedding rule: Recall@5 up by at least 0.05 and no language pair down by more than 0.03."""
    if base_recall is None or cand_recall is None:
        return False, "not measured"
    gain = cand_recall - base_recall
    worst = min(((cand_pairs[p] - b) for p, b in base_pairs.items() if b is not None and cand_pairs.get(p) is not None), default=0.0)
    ok = gain >= SWAP_RECALL_GAIN - 1e-9 and worst >= -SWAP_PAIR_LOSS - 1e-9
    return ok, f"Recall@5 {gain:+.3f}; worst language pair {worst:+.3f}"


def rerank_default(base_mrr: float | None, on_mrr: float | None, base_pairs: dict[str, float | None],
                   on_pairs: dict[str, float | None]) -> tuple[bool, str]:
    """I16 rule: reranking becomes the default when MRR improves by at least 0.03 without losing more than 0.03 on any pair."""
    if base_mrr is None or on_mrr is None:
        return False, "not measured"
    gain = on_mrr - base_mrr
    worst = min(((on_pairs[p] - b) for p, b in base_pairs.items() if b is not None and on_pairs.get(p) is not None), default=0.0)
    ok = gain >= RERANK_MRR_GAIN - 1e-9 and worst >= -SWAP_PAIR_LOSS - 1e-9
    return ok, f"MRR {gain:+.3f}; worst language pair {worst:+.3f}"
