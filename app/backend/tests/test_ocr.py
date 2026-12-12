"""OCR rules (WF-02 section 4) and OCR on text rendered in all four scripts.

The rendered-text tests use Noto fonts (Nirmala UI stands in on Windows) and skip without them. Tesseract runs
for real when it is installed with its language packs; Surya runs for real only when its models are downloaded."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from vision_fixtures import noto_font, text_image

from wele.config import load_settings
from wele.vision import ocr

P = ocr.OcrParams()
SAMPLES = {
    "Latn": ("en", ["Gradient descent", "Learning rate schedule"]),
    "Deva": ("hi", ["मशीन लर्निंग", "तंत्रिका नेटवर्क"]),
    "Taml": ("ta", ["இயந்திர கற்றல்", "நரம்பியல் வலைப்பின்னல்"]),
    "Mlym": ("ml", ["യന്ത്ര പഠനം", "ന്യൂറൽ നെറ്റ്‌വർക്ക്"]),
}
TESS_LANG = {"Latn": "eng", "Deva": "hin", "Taml": "tam", "Mlym": "mal"}


def line(text: str, x: float = 0, y: float = 0, conf: float | None = 0.9) -> ocr.Line:
    return ocr.Line(text, [x, y, x + 100, y + 20], conf)


# Rules ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("script", "expected"), [(s, (lang, s)) for s, (lang, _) in SAMPLES.items()])
def test_language_from_the_script(script: str, expected: tuple[str, str]) -> None:
    assert ocr.language_and_script(" ".join(SAMPLES[script][1]), P) == expected


def test_two_scripts_with_a_fifth_of_the_letters_each_are_mixed() -> None:
    assert ocr.language_and_script("Neural network न्यूरल नेटवर्क", P) == ("mixed", "mixed")
    assert ocr.language_and_script("A long English sentence about networks and कि", P) == ("en", "Latn")


def test_the_empty_text_rule() -> None:
    frame = ocr.build_frame([line(" a "), line("1")], "surya", P)
    assert (frame.full_text, frame.lines) == ("", [])
    assert ocr.build_frame([line("abc")], "surya", P).full_text == "abc"


def test_lines_are_put_in_reading_order_and_cleaned() -> None:
    lines = [line("second", 0, 50), line("<b>Title</b>", 0, 0), line("right", 300, 52), line("left", 0, 48)]
    frame = ocr.build_frame(lines, "surya", P)
    assert frame.full_text == "Title\nsecond\nleft\nright" or frame.full_text == "Title\nleft\nsecond\nright"
    assert frame.full_text.startswith("Title\n") and frame.full_text.endswith("right")


def test_agreement_is_one_minus_normalized_edit_distance() -> None:
    assert ocr.agreement("abcd", "abcd") == 1.0
    assert ocr.agreement("abcd", "abce") == 0.75
    assert ocr.agreement("", "") == 1.0


def test_malayalam_crosscheck_switches_to_tesseract_only_when_surya_is_unsure() -> None:
    text = "യന്ത്ര പഠനം"
    sure = ocr.build_frame([line(text, conf=0.9)], "surya", P)
    assert ocr.needs_crosscheck(sure, P)
    kept = ocr.apply_crosscheck(sure, [line("യന്ത്ര പഠന", conf=0.95)], P)
    assert kept.engine == "surya" and kept.cross_check is not None and 0 < kept.cross_check["agreement"] < 1
    unsure = ocr.build_frame([line("യന്ര പം", conf=0.4)], "surya", P)
    switched = ocr.apply_crosscheck(unsure, [line(text, conf=0.8)], P)
    assert switched.engine == "tesseract" and switched.full_text == text and switched.language == "ml"
    worse = ocr.apply_crosscheck(ocr.build_frame([line("യന്ര പം", conf=0.4)], "surya", P), [line(text, conf=0.3)], P)
    assert worse.engine == "surya"


def test_english_frames_are_not_cross_checked() -> None:
    assert not ocr.needs_crosscheck(ocr.build_frame([line("Gradient descent")], "surya", P), P)


def test_the_artifact_item_matches_the_contract() -> None:
    from wele.contracts.validate import validate

    item = ocr.apply_crosscheck(ocr.build_frame([line("യന്ത്ര പഠനം", conf=0.5)], "surya", P), [line("യന്ത്ര പഠനം", conf=0.7)], P)
    envelope_item = item.as_artifact("kf_00001")
    import uuid

    envelope = {"artifact_type": "ocr", "schema_version": "1.0", "artifact_id": str(uuid.uuid4()), "video_id": str(uuid.uuid4()),
                "variant": "", "created_at": "2026-11-06T00:00:00Z",
                "producer": {"model_ref": "ocr.surya@0123456789ab", "params_hash": "0" * 64, "pipeline_version": "0.1.0"},
                "inputs": [], "data": {"frames": [envelope_item]}}
    validate("stage_artifacts.schema.json", None, envelope)


# Rendered text, real engines ------------------------------------------------------------------------------

def _tesseract() -> ocr.PyTesseract | None:
    path = load_settings(env_file=None).tesseract_path
    if path is None or not Path(path).is_file():
        found = shutil.which("tesseract")
        path = Path(found) if found else None
    if path is None:
        return None
    engine = ocr.PyTesseract(path)
    try:
        engine.version()
    except Exception:
        return None
    return engine


def _font_or_skip(script: str) -> Path:
    font = noto_font(script)
    if font is None:
        pytest.skip(f"No font for {script} (install Noto Sans, or put it in WELE_TEST_MEDIA_DIR/fonts)")
    return font


@pytest.mark.parametrize("script", list(SAMPLES))
def test_tesseract_reads_rendered_text_in_each_script(script: str) -> None:
    engine = _tesseract()
    if engine is None:
        pytest.skip("Tesseract is not installed")
    language, lines = SAMPLES[script]
    image = text_image(lines, _font_or_skip(script))
    frame = ocr.build_frame(engine.read(image, TESS_LANG[script]), "tesseract", P)
    assert frame.language == language
    assert ocr.agreement(frame.full_text, "\n".join(lines)) >= 0.6, frame.full_text


@pytest.mark.skipif(not ocr.surya_complete(), reason="Surya's OCR models are not downloaded (wele setup models)")
def test_surya_reads_rendered_text_in_all_four_scripts() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("No CUDA GPU")
    images, expected = [], []
    for script, (language, lines) in SAMPLES.items():
        images.append(text_image(lines, _font_or_skip(script)))
        expected.append((language, "\n".join(lines)))
    engine = ocr.SuryaOcr("cuda")
    try:
        results = engine.recognize(images)
    finally:
        engine.close()
    for (language, text), lines in zip(expected, results):
        frame = ocr.build_frame(lines, "surya", P)
        assert frame.language == language, frame.full_text
        assert ocr.agreement(frame.full_text, text) >= 0.7, frame.full_text
