"""The translation module (M8, WF-05): IndicTrans2 1B in three directions, behind one :class:`Translator`.

    translator = Translator(engine)            # engine: IndicTrans2Engine (GPU fp16 or CPU int8) or a fake
    results = translator.translate(["..."], "hi", "en")

For each sentence (WF-05 sections 1, 4 and 5):

1. protected spans (times, numbers with units, URLs and e-mails, code identifiers, maths, quoted terms) become
   ``<IDn>`` placeholders, together with the toolkit's own placeholders;
2. the ported IndicTransToolkit processor pre-processes it (ADR-0015);
3. the model translates a batch (beam 4, at most 256 tokens);
4. post-processing restores the placeholders. A placeholder that did not come back -> the sentence is retried once
   without protection; still missing -> failed;
5. the script must match the target language and the length must stay within 0.3-3.0 x the input -> else failed.

The pivot translation uses the GPU engine; question answering and voice reuse :class:`Translator` with the
CPU engine for questions and answers.
"""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import regex as re

from wele.asr.guards import dominant_script, script_counts
from wele.multilingual.indic_processor import FLORES, IndicProcessor, Prepared

log = logging.getLogger("wele.multilingual")

LANGUAGES = ("en", "hi", "ta", "ml")
INDIC = ("hi", "ta", "ml")
SCRIPT_OF = {"en": "Latn", "hi": "Deva", "ta": "Taml", "ml": "Mlym"}
LANGUAGE_OF_SCRIPT = {v: k for k, v in SCRIPT_OF.items()}

INDIC_EN_KEY = "mt.indictrans2-indic-en"
EN_INDIC_KEY = "mt.indictrans2-en-indic"
INDIC_INDIC_KEY = "mt.indictrans2-indic-indic"

BEAM = 4
MAX_TOKENS = 256
GPU_BATCH = 32
MIN_LENGTH_RATIO = 0.3
MAX_LENGTH_RATIO = 3.0

Direction = Literal["indic-en", "en-indic", "indic-indic"]


def direction(src: str, tgt: str) -> Direction:
    if src == tgt or src not in LANGUAGES or tgt not in LANGUAGES:
        raise ValueError(f"No translation direction from {src!r} to {tgt!r}")
    if tgt == "en":
        return "indic-en"
    return "en-indic" if src == "en" else "indic-indic"


def model_key(src: str, tgt: str) -> str:
    return {"indic-en": INDIC_EN_KEY, "en-indic": EN_INDIC_KEY, "indic-indic": INDIC_INDIC_KEY}[direction(src, tgt)]


# Protected spans (WF-05 section 4) -------------------------------------------------------------------------

_UNITS = (r"%|ms|sec|secs|s|min|mins|h|hr|hrs|kg|g|mg|km|m|cm|mm|nm|µm|tb|gb|mb|kb|TB|GB|MB|KB|GHz|MHz|kHz|Hz|kW|W|V|mA|A|"
          r"°C|°F|px|fps|dB|bit|bits|bytes|x")
_SPAN_PATTERNS = [
    re.compile(r"`[^`\n]{1,200}`"),                                                     # text in backticks
    re.compile(r"(?:https?|ftp)://[^\s<>\"']+|www\.[^\s<>\"']+"),                        # URLs
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),                       # e-mail addresses
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b"),                                        # times 12:30, 1:02:10
    re.compile(rf"(?<![\w.])\d+(?:[.,]\d+)?\s?(?:{_UNITS})(?![\p{{L}}\p{{N}}])"),        # numbers with units
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+(?:\(\))?"),       # dotted.names (np.array)
    re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b(?:\(\))?"),                       # snake_case
    re.compile(r"\b[a-z]+(?:[A-Z][a-z0-9]*)+\b(?:\(\))?"),                               # camelCase
    re.compile(r"\b[A-Za-z_]\w*\(\)"),                                                   # call()
    re.compile(r"(?<![\p{L}\p{N}])[A-Za-z0-9.]+(?:\s*[=+\-*/^<>≤≥≠×÷]\s*[A-Za-z0-9.()]+)+(?![\p{L}\p{N}])"),  # maths
    re.compile(r"[\"“«]([^\"“”«»\n]{1,60})[\"”»]"),                                         # quoted terms
]
_LEFTOVER = re.compile(r"[<\[]\s*(?:ID|id)\s*\d+\s*[>\]]")
_MATHS_NEEDS = re.compile(r"[=+*/^<>≤≥≠×÷]|[A-Za-z]\s*-\s*[A-Za-z0-9]")


def _is_maths(span: str) -> bool:
    # "2-3" or "1990-2000" alone is a range, not maths; it needs an operator or a letter.
    return bool(_MATHS_NEEDS.search(span))


def protected_spans(text: str) -> list[str]:
    """The spans of ``text`` that must come back unchanged, longest first among overlaps, in order of appearance."""
    found: list[tuple[int, int, str]] = []
    for index, pattern in enumerate(_SPAN_PATTERNS):
        for match in pattern.finditer(text):
            span = match.group(0)
            if index == 9 and not _is_maths(span):
                continue
            if index == 10 and not re.search(r"[A-Za-z0-9]", span):
                continue  # quoted Indic words are translated; quoted Latin terms are kept
            found.append((match.start(), match.end(), span))
    found.sort(key=lambda m: (m[0], -(m[1] - m[0])))
    chosen: list[tuple[int, int, str]] = []
    end = -1
    for start, stop, span in found:
        if start >= end:
            chosen.append((start, stop, span))
            end = stop
    return list(dict.fromkeys(span.strip() for _, _, span in chosen if span.strip()))


# Quality checks (WF-05 section 5) ---------------------------------------------------------------------------

def script_ok(language: str, text: str) -> bool:
    """The output's dominant script is the target language's. Text without letters passes."""
    dominant = dominant_script(text)
    return dominant is None or dominant == SCRIPT_OF[language]


def length_ok(source: str, output: str) -> bool:
    src, out = len(source.strip()), len(output.strip())
    if src == 0:
        return out == 0
    return MIN_LENGTH_RATIO <= out / src <= MAX_LENGTH_RATIO


def dominant_indic(text: str, default: str = "hi") -> str:
    """The Indian language with the most letters in ``text`` (WF-05 section 1: mixed items)."""
    counts = script_counts(text)
    best = max(INDIC, key=lambda lang: counts.get(SCRIPT_OF[lang], 0))
    return best if counts.get(SCRIPT_OF[best], 0) > 0 else default


def line_language(text: str) -> str | None:
    """``en``/``hi``/``ta``/``ml`` by the dominant script of one line, or None for a line without letters."""
    dominant = dominant_script(text)
    return LANGUAGE_OF_SCRIPT.get(dominant) if dominant else None


# Engines -------------------------------------------------------------------------------------------------

class TranslationEngine(Protocol):
    model_ref: str

    def generate(self, inputs: Sequence[str], *, src: str, tgt: str, beam: int, max_tokens: int) -> list[str]:
        """Pre-processed inputs (``"hin_Deva eng_Latn ..."``) -> raw model outputs, one per input."""
        ...

    def close(self) -> None: ...


def repair_positional_tables(model: Any) -> int:
    """transformers 5 re-allocates non-persistent buffers after loading without filling them (see
    ``wele.vision.surya_compat``). IndicTrans2's sinusoidal position tables are such buffers: recompute them.
    Returns how many tables were repaired."""
    import torch

    repaired = 0
    for module in model.modules():
        if type(module).__name__ != "IndicTransSinusoidalPositionalEmbedding":
            continue
        weights = module.weights
        fresh = module.get_embedding(weights.shape[0], module.embedding_dim, module.padding_idx)
        with torch.no_grad():
            if weights.is_meta:
                module.register_buffer("weights", fresh.to(dtype=weights.dtype), persistent=False)
            else:
                weights.copy_(fresh.to(device=weights.device, dtype=weights.dtype))
        repaired += 1
    return repaired


class IndicTransTokenizer:
    """The checkpoint's ``tokenization_indictrans.py`` without the transformers base class, which breaks on
    transformers 5 (it sets special tokens before the base class is initialized). Same behaviour: the two language
    tags plus the source SentencePiece pieces plus ``</s>``, padded on the left; outputs are decoded with the target
    vocabulary, special tokens skipped, then the standard ``clean_up_tokenization`` spacing fixes."""

    SPECIAL = ("<s>", "<pad>", "</s>", "<unk>")

    def __init__(self, path: Any) -> None:
        import json
        from pathlib import Path

        from sentencepiece import SentencePieceProcessor

        root = Path(path)
        self.src_encoder: dict[str, int] = json.loads((root / "dict.SRC.json").read_text(encoding="utf-8"))
        tgt_encoder: dict[str, int] = json.loads((root / "dict.TGT.json").read_text(encoding="utf-8"))
        self.tgt_decoder = {v: k for k, v in tgt_encoder.items()}
        self.src_spm = SentencePieceProcessor(model_file=str(root / "model.SRC"))
        self.unk_id = self.src_encoder["<unk>"]
        self.pad_id = self.src_encoder["<pad>"]
        self.eos_id = self.src_encoder["</s>"]
        self._special_tgt = {tgt_encoder[t] for t in self.SPECIAL if t in tgt_encoder}

    def encode(self, text: str, max_length: int) -> list[int]:
        src_tag, tgt_tag, body = text.split(" ", 2)
        tokens = [src_tag, tgt_tag, *self.src_spm.EncodeAsPieces(body)]
        ids = [self.src_encoder.get(t, self.unk_id) for t in tokens][:max_length - 1]
        return [*ids, self.eos_id]

    def batch(self, texts: Sequence[str], max_length: int) -> tuple[list[list[int]], list[list[int]]]:
        encoded = [self.encode(t, max_length) for t in texts]
        width = max(len(e) for e in encoded)
        ids = [[self.pad_id] * (width - len(e)) + e for e in encoded]
        mask = [[0] * (width - len(e)) + [1] * len(e) for e in encoded]
        return ids, mask

    def decode(self, ids: Sequence[int]) -> str:
        tokens = [self.tgt_decoder.get(i, "<unk>") for i in ids if i not in self._special_tgt]
        text = "".join(tokens).replace("▁", " ").strip()
        for old, new in ((" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"), (" n't", "n't"), (" 'm", "'m"),
                         (" 's", "'s"), (" 've", "'ve"), (" 're", "'re")):
            text = text.replace(old, new)
        return text


class IndicTrans2Engine:
    """One IndicTrans2 1B checkpoint. ``device="cuda"`` loads fp16 (the GPU provider); ``device="cpu"`` loads fp32 and
    quantizes the linear layers to int8 (the CPU provider). Loads from the local cache only."""

    def __init__(self, path: Any, model_ref: str, *, device: str) -> None:
        import torch

        from wele.multilingual import indictrans_compat

        indictrans_compat.apply()
        self.model_ref = model_ref
        self.device = device
        self._lock = threading.Lock()
        self.tokenizer = IndicTransTokenizer(path)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        model = indictrans_compat.model_class(path).from_pretrained(str(path), local_files_only=True, dtype=dtype)
        repaired = repair_positional_tables(model)
        model.eval()
        if device.startswith("cuda"):
            model = model.to(device)
        else:
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        self.model = model
        log.info("Loaded %s on %s (%d position tables repaired)", model_ref, device, repaired)

    def generate(self, inputs: Sequence[str], *, src: str, tgt: str, beam: int = BEAM, max_tokens: int = MAX_TOKENS) -> list[str]:
        import torch

        if not inputs:
            return []
        with self._lock, torch.inference_mode():
            model = self.model
            if model is None:
                raise RuntimeError(f"{self.model_ref} was unloaded")
            ids, mask = self.tokenizer.batch(inputs, max_tokens)
            device = next(model.parameters()).device
            out = model.generate(input_ids=torch.tensor(ids, device=device), attention_mask=torch.tensor(mask, device=device),
                                 use_cache=True, min_length=0, max_length=max_tokens, num_beams=beam,
                                 num_return_sequences=1)
            return [self.tokenizer.decode(row) for row in out.detach().cpu().tolist()]

    def close(self) -> None:
        with self._lock:  # never under a generate() that is running
            model, self.model = getattr(self, "model", None), None
        del model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


# The translator -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Translation:
    source: str
    text: str  # "" when failed
    ok: bool
    reason: str | None = None  # placeholder_missing | script_mismatch | length | empty


_processor: IndicProcessor | None = None
_processor_lock = threading.Lock()


def processor() -> IndicProcessor:
    global _processor
    with _processor_lock:
        if _processor is None:
            _processor = IndicProcessor()
        return _processor


class Translator:
    def __init__(self, engine: TranslationEngine, *, batch_size: int = GPU_BATCH, beam: int = BEAM,
                 max_tokens: int = MAX_TOKENS) -> None:
        self.engine = engine
        self.batch_size = max(1, batch_size)
        self.beam = beam
        self.max_tokens = max_tokens

    def _run(self, sentences: Sequence[str], src: str, tgt: str, protect: bool) -> list[tuple[str, Prepared]]:
        proc = processor()
        prepared = [proc.preprocess(s, FLORES[src], FLORES[tgt], find_spans=protected_spans if protect else None, protect=protect)
                    for s in sentences]
        outputs: list[str] = []
        for i in range(0, len(prepared), self.batch_size):
            chunk = prepared[i:i + self.batch_size]
            outputs.extend(self.engine.generate([p.text for p in chunk], src=src, tgt=tgt, beam=self.beam, max_tokens=self.max_tokens))
        if len(outputs) != len(prepared):
            raise RuntimeError(f"The translation engine returned {len(outputs)} outputs for {len(prepared)} inputs")
        return [(proc.postprocess(out, FLORES[tgt], prep), prep) for out, prep in zip(outputs, prepared)]

    @staticmethod
    def _missing(text: str, prepared: Prepared) -> bool:
        if _LEFTOVER.search(text):
            return True
        return any(original not in text for original in prepared.placeholders.values())

    def translate(self, sentences: Sequence[str], src: str, tgt: str) -> list[Translation]:
        """Translate each sentence; never raises for one bad sentence (it comes back with ``ok=False``)."""
        direction(src, tgt)
        results: list[Translation | None] = [None] * len(sentences)
        todo: list[int] = []
        for i, sentence in enumerate(sentences):
            if not sentence.strip():
                results[i] = Translation(sentence, "", False, "empty")
            else:
                todo.append(i)
        first = self._run([sentences[i] for i in todo], src, tgt, protect=True)
        retry: list[int] = []
        for i, (text, prepared) in zip(todo, first):
            if prepared.placeholders and self._missing(text, prepared):
                retry.append(i)  # WF-05 section 4: once more without protection
            else:
                results[i] = self._check(sentences[i], text, tgt)
        if retry:
            second = self._run([sentences[i] for i in retry], src, tgt, protect=False)
            for i, (text, _) in zip(retry, second):
                results[i] = Translation(sentences[i], "", False, "placeholder_missing") if _LEFTOVER.search(text) \
                    else self._check(sentences[i], text, tgt)
        return [r for r in results if r is not None]

    @staticmethod
    def _check(source: str, text: str, tgt: str) -> Translation:
        text = text.strip()
        if not text:
            return Translation(source, "", False, "empty")
        if not script_ok(tgt, text):
            return Translation(source, "", False, "script_mismatch")
        if not length_ok(source, text):
            return Translation(source, "", False, "length")
        return Translation(source, text, True)
