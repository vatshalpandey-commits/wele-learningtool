"""IndicTrans2 pre- and post-processing: a plain-Python port of IndicTransToolkit 1.1.1's ``IndicProcessor`` (ADR-0015).

Upstream: https://github.com/VarunGumma/IndicTransToolkit, ``IndicTransToolkit/processor.pyx`` (version 1.1.1).

    MIT License. Copyright (c) Varun Gumma.
    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright
    notice and this permission notice shall be included in all copies or substantial portions of the Software.
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

The toolkit ships no Windows wheel and its Cython build needs a C compiler (risk R10). The logic below is upstream's,
with the Cython type declarations removed. The one change: upstream keeps each sentence's placeholder map in a queue
between ``preprocess_batch`` and ``postprocess_batch`` (and blocks if the calls don't pair up). Here
:meth:`IndicProcessor.preprocess` returns the map and :meth:`IndicProcessor.postprocess` takes it, so a batch can be
retried safely. ``find_spans`` lets WF-05 section 4 protect more spans with the same ``<IDn>`` placeholders.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import regex as re

FLORES_TO_ISO: dict[str, str] = {
    "asm_Beng": "as", "awa_Deva": "hi", "ben_Beng": "bn", "bho_Deva": "hi", "brx_Deva": "hi", "doi_Deva": "hi",
    "eng_Latn": "en", "gom_Deva": "kK", "gon_Deva": "hi", "guj_Gujr": "gu", "hin_Deva": "hi", "hne_Deva": "hi",
    "kan_Knda": "kn", "kas_Arab": "ur", "kas_Deva": "hi", "kha_Latn": "en", "lus_Latn": "en", "mag_Deva": "hi",
    "mai_Deva": "hi", "mal_Mlym": "ml", "mar_Deva": "mr", "mni_Beng": "bn", "mni_Mtei": "hi", "npi_Deva": "ne",
    "ory_Orya": "or", "pan_Guru": "pa", "san_Deva": "hi", "sat_Olck": "or", "snd_Arab": "ur", "snd_Deva": "hi",
    "tam_Taml": "ta", "tel_Telu": "te", "urd_Arab": "ur", "unr_Deva": "hi",
}

# WeLe's ISO 639-1 codes -> IndicTrans2's FLORES codes.
FLORES: dict[str, str] = {"en": "eng_Latn", "hi": "hin_Deva", "ta": "tam_Taml", "ml": "mal_Mlym"}

# Indic digits of every script -> ASCII digits (upstream's table).
_ZEROS = ("\u09e6", "\u0ae6", "\u0ce6", "\u0966", "\u0660", "\uabf0", "\u0b66", "\u0a66", "\u1c50", "\u06f0")
_DIGITS: dict[int, str] = {}
for _zero in _ZEROS:
    for _d in range(10):
        _DIGITS[ord(_zero) + _d] = str(_d)
for _d in range(10):  # Telugu digits are listed for 1-9 upstream (U+0C66 is not in the table)
    if _d:
        _DIGITS[0x0C66 + _d] = str(_d)
for _d in range(10):
    _DIGITS[ord("0") + _d] = str(_d)

_MULTISPACE = re.compile(r"[ ]{2,}")
_DIGIT_SPACE_PERCENT = re.compile(r"(\d) %")
_DOUBLE_QUOT_PUNC = re.compile(r"\"([,\.]+)")
_DIGIT_NBSP_DIGIT = re.compile(r"(\d) (\d)")
_END_BRACKET_SPACE_PUNC = re.compile(r"\) ([\.!:?;,])")

URL_PATTERN = re.compile(r"\b(?<![\w/.])(?:(?:https?|ftp)://)?(?:(?:[\w-]+\.)+(?!\.))(?:[\w/\-?#&=%.]+)+(?!\.\w+)\b")
NUMERAL_PATTERN = re.compile(
    r"(~?\d+\.?\d*\s?%?\s?-?\s?~?\d+\.?\d*\s?%|~?\d+%|\d+[-\/.,:']\d+[-\/.,:'+]\d+(?:\.\d+)?|\d+[-\/.:'+]\d+(?:\.\d+)?)")
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}")
OTHER_PATTERN = re.compile(r"[A-Za-z0-9]*[#|@]\w+")

_PUNC_REPLACEMENTS = [
    (re.compile(r"\r"), ""),
    (re.compile(r"\(\s*"), "("),
    (re.compile(r"\s*\)"), ")"),
    (re.compile(r"\s:\s?"), ":"),
    (re.compile(r"\s;\s?"), ";"),
    (re.compile(r"[`´‘‚’]"), "'"),
    (re.compile(r"[„“”«»]"), '"'),
    (re.compile(r"[–—]"), "-"),
    (re.compile(r"\.\.\."), "..."),
    (re.compile(r" %"), "%"),
    (re.compile(r"nº "), "nº "),
    (re.compile(r" ºC"), " ºC"),
    (re.compile(r" [?!;]"), lambda m: m.group(0).strip()),
    (re.compile(r", "), ", "),
]

# Ways the model is known to mangle "ID" in a placeholder (upstream's list, including its missing comma that joins two
# entries, kept as is so the maps match the toolkit's).
INDIC_FAILURE_CASES = [
    "آی ڈی ", "ꯑꯥꯏꯗꯤ", "आईडी", "आई . डी . ", "आई . डी .", "आई. डी. ", "आई. डी.", "आय. डी. ", "आय. डी.", "आय . डी . ",
    "आय . डी ." "आइ . डी . ", "आइ . डी .", "आइ. डी. ", "आइ. डी.", "ऐटि", "آئی ڈی ", "ᱟᱭᱰᱤ ᱾", "आयडी", "ऐडि", "आइडि", "ᱟᱭᱰᱤ",
]


def placeholder_variants(serial: int) -> list[str]:
    """Every spelling of placeholder ``serial`` that post-processing maps back (upstream's list)."""
    n = serial
    out = [f"<ID{n}>", f"< ID{n} >", f"[ID{n}]", f"[ ID{n} ]", f"[ID {n}]", f"<ID{n}]", f"< ID{n}]", f"<ID{n} ]",
           f"<id{n}>", f"< id{n} >", f"[id{n}]", f"[ id{n} ]", f"[id {n}]", f"<id{n}]", f"< id{n}]", f"<id{n} ]"]
    for case in INDIC_FAILURE_CASES:
        out += [f"<{case}{n}>", f"< {case}{n} >", f"< {case} {n} >", f"<{case} {n}]", f"< {case} {n} ]", f"[{case}{n}]",
                f"[{case} {n}]", f"[ {case}{n} ]", f"[ {case} {n} ]", f"{case} {n}", f"{case}{n}"]
    return out


@dataclass
class Prepared:
    """One pre-processed sentence: the model input and the placeholders it carries (serial -> original text)."""

    text: str
    placeholders: dict[int, str] = field(default_factory=dict)

    def entity_map(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for serial, original in self.placeholders.items():
            for variant in placeholder_variants(serial):
                out[variant] = original
        return out


def punc_norm(text: str) -> str:
    for pattern, replacement in _PUNC_REPLACEMENTS:
        text = pattern.sub(replacement, text)
    text = _MULTISPACE.sub(" ", text)
    text = _END_BRACKET_SPACE_PUNC.sub(r")\1", text)
    text = _DIGIT_SPACE_PERCENT.sub(r"\1%", text)
    text = _DOUBLE_QUOT_PUNC.sub(r'\1"', text)
    text = _DIGIT_NBSP_DIGIT.sub(r"\1.\2", text)
    return text.strip()


class IndicProcessor:
    def __init__(self) -> None:
        from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
        from indicnlp.tokenize import indic_detokenize, indic_tokenize
        from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator
        from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer

        self._indic_tokenize, self._indic_detokenize = indic_tokenize, indic_detokenize
        self._normalizers: dict[str, object] = {}
        self._factory = IndicNormalizerFactory()
        self._en_tok = MosesTokenizer(lang="en")
        self._en_normalizer = MosesPunctNormalizer()
        self._en_detok = MosesDetokenizer(lang="en")
        self._xliterator = UnicodeIndicTransliterator()

    def _normalizer(self, iso: str) -> object:
        if iso not in self._normalizers:
            self._normalizers[iso] = self._factory.get_normalizer(iso)
        return self._normalizers[iso]

    # Placeholders -------------------------------------------------------------------------------------------
    @staticmethod
    def wrap_with_placeholders(text: str, extra_spans: Sequence[str] = ()) -> tuple[str, dict[int, str]]:
        """Upstream's placeholder wrapping. ``extra_spans`` (WF-05 section 4) are protected first, in the order given."""
        serial = 1
        found: dict[int, str] = {}
        for span in extra_spans:
            if span and span in text:
                text = text.replace(span, f"<ID{serial}>")
                found[serial] = span
                serial += 1
        for pattern in (EMAIL_PATTERN, URL_PATTERN, NUMERAL_PATTERN, OTHER_PATTERN):
            for match in set(pattern.findall(text)):
                if pattern is URL_PATTERN and len(match.replace(".", "")) < 4:
                    continue
                if pattern is NUMERAL_PATTERN and len(match.replace(" ", "").replace(".", "").replace(":", "")) < 4:
                    continue
                if re.fullmatch(r"<?ID\d+>?", match) or match not in text:
                    continue
                text = text.replace(match, f"<ID{serial}>")
                found[serial] = match
                serial += 1
        text = re.sub(r"\s+", " ", text).replace(">/", ">").replace("]/", "]")
        return text, found

    # Pre-processing -----------------------------------------------------------------------------------------
    def preprocess(self, sentence: str, src_lang: str, tgt_lang: str, *,
                   find_spans: Callable[[str], Sequence[str]] | None = None, protect: bool = True) -> Prepared:
        """One sentence -> ``"<src> <tgt> <tokens>"``. ``src_lang``/``tgt_lang`` are FLORES codes (``hin_Deva``).
        ``find_spans`` gets the punctuation-normalized text and returns the extra spans to protect."""
        iso = FLORES_TO_ISO.get(src_lang, "hi")
        script = src_lang.split("_")[1]
        sentence = punc_norm(sentence)
        sentence = sentence.translate(_DIGITS)
        placeholders: dict[int, str] = {}
        if protect:
            sentence, placeholders = self.wrap_with_placeholders(sentence, find_spans(sentence) if find_spans else ())
        if iso == "en":
            normed = self._en_normalizer.normalize(sentence.strip())
            processed = " ".join(self._en_tok.tokenize(normed, escape=False))
        else:
            normed = self._normalizer(iso).normalize(sentence.strip())  # type: ignore[attr-defined]
            processed = " ".join(self._indic_tokenize.trivial_tokenize(normed, iso))
            if script not in ("Arab", "Aran", "Olck", "Mtei", "Latn"):
                processed = self._xliterator.transliterate(processed, iso, "hi").replace(" ् ", "्")
        return Prepared(f"{src_lang} {tgt_lang} {processed.strip()}", placeholders)

    def preprocess_batch(self, batch: Sequence[str], src_lang: str, tgt_lang: str, **kwargs: object) -> list[Prepared]:
        return [self.preprocess(s, src_lang, tgt_lang, **kwargs) for s in batch]  # type: ignore[arg-type]

    # Post-processing ----------------------------------------------------------------------------------------
    def postprocess(self, sentence: str, lang: str, prepared: Prepared | None = None) -> str:
        """Model output -> text: restore placeholders, then detokenize (and undo script unification) for ``lang``."""
        lang_code, script = lang.split("_", 1)
        iso = FLORES_TO_ISO.get(lang, "hi")
        if script in ("Arab", "Aran"):
            sentence = sentence.replace(" ؟", "؟").replace(" ۔", "۔").replace(" ،", "،").replace("ٮ۪", "ؠ")
        if lang_code == "ory":
            sentence = sentence.replace("ଯ଼", "ୟ")
        if prepared is not None:
            for key, value in prepared.entity_map().items():
                sentence = sentence.replace(key, value)
        if lang == "eng_Latn":
            return str(self._en_detok.detokenize(sentence.split(" ")))
        xlated = self._xliterator.transliterate(sentence, "hi", iso)
        return str(self._indic_detokenize.trivial_detokenize(xlated, iso))

    def postprocess_batch(self, sentences: Sequence[str], lang: str, prepared: Sequence[Prepared]) -> list[str]:
        return [self.postprocess(s, lang, p) for s, p in zip(sentences, prepared, strict=True)]
