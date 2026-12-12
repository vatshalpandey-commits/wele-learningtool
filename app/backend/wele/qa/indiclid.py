"""IndicLID for questions typed in Latin letters (M8, I14, WF-04 section 2).

AI4Bharat's IndicLID is a two-stage identifier. For romanized text, IndicLID-FTR (a fastText classifier) answers
when it is confident (score > 0.6); otherwise the slower IndicLID-BERT decides. WeLe always asks BERT first (12 ms) and
uses FTR only when BERT is missing or fails. Labels look like ``hin_Latn``.
WeLe only needs to tell English from romanized Hindi, Tamil and Malayalam, so the native-script model (FTN) is not
used: the script of the question already decides those cases.

Files (downloaded by ``wele setup models``, see :mod:`wele.qa.setup_hook`; the API never goes online)::

    <HF_HOME>/wele/indiclid/ftr/model_baseline_roman.bin
    <HF_HOME>/wele/indiclid/bert/basline_nn_simple.pt          (upstream's spelling)
    + the tokenizer ``ai4bharat/IndicBERTv2-MLM-only`` in the Hugging Face cache

Upstream ships IndicLID-BERT as a whole pickled model, and unpickling runs code from the file. ADR-0022: this module
never unpickles. ``wele setup models`` checks the pickle's full SHA-256 against :data:`BERT_SHA256`, converts it once to
``bert/model.safetensors`` and ``bert/config.json`` (:func:`wele.qa.setup_hook.convert_bert`) and deletes it. At run
time only tensors are read. An install that still has only the pickle uses IndicLID-FTR alone and says to run setup.
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any

log = logging.getLogger("wele.qa")

# Romanized Urdu is written almost exactly like romanized Hindi, and IndicLID often picks it for short Hindi questions.
LANGUAGE_OF_LABEL = {"eng_Latn": "en", "hin_Latn": "hi", "urd_Latn": "hi", "tam_Latn": "ta", "mal_Latn": "ml"}
FTR_FILE = ("ftr", "model_baseline_roman.bin")
BERT_FILE = ("bert", "basline_nn_simple.pt")  # upstream's pickle: read only by setup, once, then deleted
BERT_SAFE_FILE = ("bert", "model.safetensors")
BERT_CONFIG_FILE = ("bert", "config.json")
# ADR-0022: the full SHA-256 of basline_nn_simple.pt from AI4Bharat's GitHub release v1.0, as downloaded over HTTPS on
# 2026-11-07. GitHub publishes no digest for that asset, so this was not checked against an independent source; the
# user accepted it as the trusted file on 2026-12-02. Setup refuses any other file.
BERT_SHA256 = "38462faf42b8b0a5ef66a548abffcf6b7e91f5f5576b54d39a6de96da4a4ce1c"
TOKENIZER_ID = "ai4bharat/IndicBERTv2-MLM-only"
MAX_CHARS = 1000


BERT_CONFIG_KEYS = ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "hidden_act",
                    "hidden_dropout_prob", "attention_probs_dropout_prob", "max_position_embeddings", "type_vocab_size",
                    "initializer_range", "layer_norm_eps", "pad_token_id", "position_embedding_type", "classifier_dropout")


def load_bert(root: Path | None = None) -> Any:
    """IndicLID-BERT from ``model.safetensors`` and ``config.json``: tensors only, no code from the files."""
    import json

    from safetensors.torch import load_model
    from transformers import BertConfig, BertForSequenceClassification

    config = BertConfig.from_dict(json.loads(bert_config_path(root).read_text(encoding="utf-8")))
    model = BertForSequenceClassification(config)
    missing, unexpected = load_model(model, str(bert_safe_path(root)), strict=False)
    if missing or [k for k in unexpected if not k.endswith("position_ids")]:
        raise ValueError(f"the weights do not fit the model (missing {list(missing)[:3]}, unexpected {list(unexpected)[:3]})")
    return model.eval()


def indiclid_dir() -> Path:
    """Where the IndicLID files live: next to the Hugging Face cache (models stay out of ``local-storage``)."""
    import huggingface_hub.constants as hf

    return Path(hf.HF_HOME) / "wele" / "indiclid"


def ftr_path(root: Path | None = None) -> Path:
    return (root or indiclid_dir()).joinpath(*FTR_FILE)


def bert_path(root: Path | None = None) -> Path:
    return (root or indiclid_dir()).joinpath(*BERT_FILE)


def bert_safe_path(root: Path | None = None) -> Path:
    return (root or indiclid_dir()).joinpath(*BERT_SAFE_FILE)


def bert_config_path(root: Path | None = None) -> Path:
    return (root or indiclid_dir()).joinpath(*BERT_CONFIG_FILE)


def has_safe_bert(root: Path | None = None) -> bool:
    return bert_safe_path(root).is_file() and bert_config_path(root).is_file()


def indiclid_complete(root: Path | None = None) -> bool:
    """FTR and the converted BERT are there (ADR-0022: the pickle alone is not enough)."""
    return ftr_path(root).is_file() and has_safe_bert(root)


def indiclid_revision(root: Path | None = None) -> str:
    """The first 12 hex digits of the SHA-256 of the FTR file and the BERT weights together."""
    digest = hashlib.sha256()
    bert = bert_safe_path(root) if bert_safe_path(root).is_file() else bert_path(root)
    for path in (ftr_path(root), bert):
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()[:12]


def clean(text: str) -> str:
    """fastText reads one line: newlines and surplus spaces are removed."""
    return re.sub(r"\s+", " ", text).strip()[:MAX_CHARS]


def language_of(label: str) -> str:
    """``hin_Latn`` -> ``hi``. Any other label (another Indian language, ``other``) is ``en``: WeLe answers those as typed."""
    return LANGUAGE_OF_LABEL.get(label.removeprefix("__label__"), "en")


class IndicLid:
    """The query language identifier: ``detect(text)`` -> ``en`` | ``hi`` | ``ta`` | ``ml``. CPU only."""

    def __init__(self, root: Path | None = None, *, ftr: Any = None, bert: Any = None, tokenizer: Any = None) -> None:
        self.root = root or indiclid_dir()
        if ftr is None:
            import fasttext  # fasttext-predict: the predict-only build with Windows wheels (version pinned in pyproject.toml)

            ftr = fasttext.load_model(str(ftr_path(self.root)))
        self._ftr = ftr
        self._bert, self._tokenizer = bert, tokenizer
        if bert is None and has_safe_bert(self.root):
            self._load_bert()
        elif bert is None and bert_path(self.root).is_file():
            log.warning("IndicLID-BERT is still the downloaded pickle, which WeLe no longer loads (ADR-0022); IndicLID-FTR decides "
                        "alone until `wele setup models --only query_lid.indiclid` converts it")

    def _load_bert(self) -> None:
        try:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)
            self._bert = load_bert(self.root)
            wrong = [(text, want, got) for text, want in SELF_CHECK if (got := self._safe_bert(text)) != want]
            if wrong:  # the output-layer order below is unverified until the real model has been run: never trust a wrong one
                raise ValueError(f"its labels disagree with the self-check sentences ({wrong[0]})")
        except Exception as error:
            self._bert = self._tokenizer = None
            log.warning("IndicLID-BERT could not be loaded (%s: %s); IndicLID-FTR decides alone", type(error).__name__, error)

    def _safe_bert(self, text: str) -> str:
        return language_of(self._bert_label(text))

    @property
    def has_bert(self) -> bool:
        return self._bert is not None

    def scores(self, text: str) -> tuple[str, float]:
        """The FTR label and score of the text."""
        labels, probs = self._ftr.predict(clean(text), k=1)
        return str(labels[0]).removeprefix("__label__"), float(probs[0])

    def detect(self, text: str) -> str:
        """IndicLID-BERT decides (about 12 ms on the CPU); IndicLID-FTR decides when BERT is missing or fails.

        AI4Bharat hands over to BERT only when FTR is below 0.6. On short questions FTR is often confidently wrong
        (a Tamil question at 0.65 came back as Malayalam, a Hindi question full of digits as English at 0.99), and BERT
        was right on all of them, so WeLe always asks BERT first.
        """
        if self._bert is not None:
            try:
                return language_of(self._bert_label(text))
            except Exception as error:
                log.warning("IndicLID-BERT failed (%s: %s); using IndicLID-FTR", type(error).__name__, error)
        return language_of(self.scores(text)[0])

    def _bert_label(self, text: str) -> str:
        import torch

        batch = self._tokenizer([clean(text)], return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            out = self._bert(batch["input_ids"], attention_mask=batch["attention_mask"])
        return BERT_LABELS[int(torch.argmax(out.logits, dim=1)[0])]

    def close(self) -> None:
        self._ftr = self._bert = self._tokenizer = None


# The class order of IndicLID-BERT's output layer (upstream ``IndicLID_lang_code_dict_reverse``, Roman classes). English,
# Hindi, Tamil, Malayalam and Urdu were confirmed against the real model; :data:`SELF_CHECK` turns BERT off when a
# model with another order is installed.
SELF_CHECK: list[tuple[str, str]] = [
    ("what is explained about the learning rate in this lecture", "en"),
    ("is video mein gradient descent kaise samjhaya gaya hai", "hi"),
    ("indha video la learning rate pathi enna sollirukkanga", "ta"),
    ("ee videoyil learning rate ne kurichu entha paranjathu", "ml"),
]
BERT_LABELS: list[str] = [
    "asm_Latn", "ben_Latn", "brx_Latn", "guj_Latn", "hin_Latn", "kan_Latn", "kas_Latn", "kok_Latn", "mai_Latn",
    "mal_Latn", "mni_Latn", "mar_Latn", "nep_Latn", "ory_Latn", "pan_Latn", "san_Latn", "snd_Latn", "tam_Latn",
    "tel_Latn", "urd_Latn", "eng_Latn", "other",
]
