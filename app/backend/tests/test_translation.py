"""The translation module (WF-05): the ported IndicTransToolkit processor (ADR-0015), protected spans, the retry
and quality rules, and real IndicTrans2 runs (skipped when the models are not downloaded)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import regex as re

from wele.multilingual import translation as mt
from wele.multilingual.indic_processor import IndicProcessor


@pytest.fixture(scope="module")
def proc() -> IndicProcessor:
    return IndicProcessor()


# The processor (golden cases from IndicTransToolkit 1.1.1's behaviour) ----------------------------------------

@pytest.mark.parametrize(("sentence", "src", "expected", "placeholders"), [
    ("मशीन लर्निंग में 12:30 पर gradient_descent देखें https://example.com", "hin_Deva",
     "hin_Deva eng_Latn मशीन लर्निंग में < ID3 > पर < ID1 > देखें < ID2 >",
     {1: "gradient_descent", 2: "https://example.com", 3: "12:30"}),
    ("இப்போது கிரேடியன்ட் டிசென்ட் எப்படி வேலை செய்கிறது", "tam_Taml",
     "tam_Taml eng_Latn इप्पोतु किरेटियऩ्ट् टिचॆऩ्ट् ऎप्पटि वेलै चॆय्किऱतु", {}),
    ("ഇത് ഒരു പരീക്ഷണമാണ്.", "mal_Mlym", "mal_Mlym eng_Latn इत् ऒरु परीक्षणमाण् .", {}),
])
def test_preprocessing_tags_unifies_the_script_and_restores_it(proc: IndicProcessor, sentence: str, src: str, expected: str,
                                                               placeholders: dict[int, str]) -> None:
    prepared = proc.preprocess(sentence, src, "eng_Latn", find_spans=lambda t: ["gradient_descent"] if "gradient_descent" in t else [])
    assert prepared.text == expected and prepared.placeholders == placeholders
    body = prepared.text.split(" ", 2)[2]
    assert proc.postprocess(body, src, prepared) == sentence  # back to the source script, spans restored


def test_english_preprocessing_and_detokenizing(proc: IndicProcessor) -> None:
    prepared = proc.preprocess("Visit example.com at 12:30, it is a test.", "eng_Latn", "hin_Deva")
    assert prepared.text == "eng_Latn hin_Deva Visit < ID1 > at < ID2 > , it is a test ."
    assert proc.postprocess(prepared.text.split(" ", 2)[2], "eng_Latn", prepared) == "Visit example.com at 12:30, it is a test."


def test_mangled_placeholders_are_restored_too(proc: IndicProcessor) -> None:
    prepared = proc.preprocess("कोड np.array है", "hin_Deva", "eng_Latn", find_spans=mt.protected_spans)
    assert prepared.placeholders == {1: "np.array"}
    for spelling in ("<ID1>", "[ID1]", "< ID1 >", "आईडी1"):
        assert proc.postprocess(f"The code is {spelling}", "eng_Latn", prepared) == "The code is np.array"


def test_indic_digits_become_ascii(proc: IndicProcessor) -> None:
    assert proc.preprocess("कक्षा १२३", "hin_Deva", "eng_Latn", protect=False).text == "hin_Deva eng_Latn कक्षा 123"


# Protected spans (WF-05 section 4) ----------------------------------------------------------------------------

def test_protected_spans_cover_every_kind() -> None:
    text = ("12:30 और 1:02:10 पर 5 GB, 3.5 ms; https://wele.local/x और me@site.org; np.array, gradient_descent, "
            "learningRate, `x = y`, train() और x^2 + y = 3; उसने \"Adam\" कहा। साल 2019-2020")
    assert mt.protected_spans(text) == [
        "12:30", "1:02:10", "5 GB", "3.5 ms", "https://wele.local/x", "me@site.org", "np.array", "gradient_descent",
        "learningRate", "`x = y`", "train()", "x^2 + y = 3", "\"Adam\""]


class EchoEngine:
    """Answers in English and keeps the placeholders; ``drop`` makes it lose them in the first ``drop`` calls."""

    model_ref = "mt.fake@000000"

    def __init__(self, drop: int = 0, leftover: bool = False) -> None:
        self.drop, self.leftover, self.calls = drop, leftover, 0
        self.inputs: list[str] = []

    def generate(self, inputs: Sequence[str], *, src: str, tgt: str, beam: int, max_tokens: int) -> list[str]:
        self.calls += 1
        self.inputs.extend(inputs)
        out = []
        for text in inputs:
            body = text.split(" ", 2)[2]
            holders = re.findall(r"<\s*ID\s*\d+\s*>", body)
            if self.calls <= self.drop:
                holders = holders[1:]
            if self.leftover:
                holders = ["<ID9>"]
            out.append(" ".join(["This", "is", *(["word"] * max(1, len(body) // 8)), *holders]) + ".")
        return out

    def close(self) -> None:
        pass


def test_protected_spans_survive_a_round_trip() -> None:
    sentence = "हम 12:30 पर np.array और gradient_descent का 5 GB डेटा https://wele.local पर देखेंगे"
    engine = EchoEngine()
    (result,) = mt.Translator(engine).translate([sentence], "hi", "en")
    assert result.ok, result
    for span in ("12:30", "np.array", "gradient_descent", "5 GB", "https://wele.local"):
        assert span in result.text
    assert "np.array" not in engine.inputs[0] and "<" in engine.inputs[0], "the model never sees a protected span"


def test_a_lost_placeholder_is_retried_once_without_protection() -> None:
    engine = EchoEngine(drop=1)
    (result,) = mt.Translator(engine).translate(["यह np.array है और यह भी"], "hi", "en")
    assert result.ok and engine.calls == 2
    assert "<" not in engine.inputs[-1], "the retry runs without placeholders"


def test_a_placeholder_still_missing_after_the_retry_fails() -> None:
    (result,) = mt.Translator(EchoEngine(leftover=True)).translate(["यह np.array है"], "hi", "en")
    assert (result.ok, result.reason, result.text) == (False, "placeholder_missing", "")


def test_script_and_length_checks() -> None:
    assert mt.script_ok("en", "Hello world") and not mt.script_ok("en", "नमस्ते दुनिया") and mt.script_ok("hi", "१२३ 2024")
    assert mt.length_ok("a" * 10, "b" * 3) and not mt.length_ok("a" * 10, "b" * 2) and not mt.length_ok("a" * 10, "b" * 31)

    class Wrong(EchoEngine):
        def generate(self, inputs, **kwargs):  # type: ignore[no-untyped-def]
            return ["यह हिंदी है" if "short" not in t else "x" for t in inputs]

    results = mt.Translator(Wrong()).translate(["यह एक लंबा वाक्य है जो अनुवाद होगा", "short यह एक लंबा वाक्य है", "   "], "hi", "en")
    assert [r.reason for r in results] == ["script_mismatch", "length", "empty"]


def test_directions_and_model_keys() -> None:
    assert mt.model_key("hi", "en") == mt.INDIC_EN_KEY and mt.model_key("en", "ta") == mt.EN_INDIC_KEY
    assert mt.model_key("ta", "ml") == mt.INDIC_INDIC_KEY
    with pytest.raises(ValueError):
        mt.direction("en", "en")
    assert mt.dominant_indic("यह gradient_descent है") == "hi" and mt.dominant_indic("only latin") == "hi"
    assert mt.line_language("learning_rate = 0.01") == "en" and mt.line_language("உதாரணம்") == "ta" and mt.line_language("123") is None


# Real IndicTrans2 (skipped without the models) ---------------------------------------------------------------

def _engine(key: str, device: str) -> mt.IndicTrans2Engine:
    from wele.asr.engines import ModelMissing, resolve_local

    try:
        model = resolve_local(key)
    except ModelMissing:
        pytest.skip(f"{key} is not downloaded")
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            pytest.skip("No CUDA GPU")
    return mt.IndicTrans2Engine(model.path, model.ref, device=device)


def test_real_indictrans2_indic_en_on_the_gpu() -> None:
    engine = _engine(mt.INDIC_EN_KEY, "cuda")
    try:
        repaired = [m for m in engine.model.modules() if type(m).__name__ == "IndicTransSinusoidalPositionalEmbedding"]
        assert repaired and all(float(m.weights[5].abs().sum()) > 1 for m in repaired), "position tables are filled"
        results = mt.Translator(engine).translate([
            "आज हम मशीन लर्निंग के बारे में बात करेंगे।",
            "12:30 पर हम gradient_descent फ़ंक्शन देखेंगे।",
        ], "hi", "en")
        tamil = mt.Translator(engine).translate(["இப்போது கிரேடியன்ட் டிசென்ட் எப்படி வேலை செய்கிறது என்று பார்ப்போம்"], "ta", "en")
        malayalam = mt.Translator(engine).translate(["ഇന്ന് നമ്മൾ ന്യൂറൽ നെറ്റ്‌വർക്കുകളെക്കുറിച്ച് പഠിക്കും."], "ml", "en")
    finally:
        engine.close()
    assert all(r.ok for r in [*results, *tamil, *malayalam]), [*results, *tamil, *malayalam]
    assert "machine learning" in results[0].text.lower()
    assert "12:30" in results[1].text and "gradient_descent" in results[1].text
    assert "gradient descent" in tamil[0].text.lower() and "neural network" in malayalam[0].text.lower()


def test_real_indictrans2_en_indic_on_the_cpu_int8() -> None:
    engine = _engine(mt.EN_INDIC_KEY, "cpu")
    try:
        results = [mt.Translator(engine, batch_size=8).translate(["Today we will learn about neural networks."], "en", t)[0]
                   for t in ("hi", "ta", "ml")]
    finally:
        engine.close()
    assert all(r.ok for r in results), results
    from wele.asr.guards import dominant_script

    assert [dominant_script(r.text) for r in results] == ["Deva", "Taml", "Mlym"]
