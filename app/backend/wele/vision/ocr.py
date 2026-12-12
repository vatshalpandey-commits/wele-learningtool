"""OCR rules and engines (WF-02 section 4).

* Surya detection + recognition (GPU) gives lines with a box and a confidence; lines are put in reading order.
* Language and script come from the Unicode ranges of the letters: Devanagari -> ``hi``, Tamil -> ``ta``,
  Malayalam -> ``ml``, Latin -> ``en``; two scripts with >= 20 % of the letters each -> ``mixed``.
* Malayalam cross-check (R7): a frame with >= 30 % Malayalam letters is also read by Tesseract ``mal+eng`` on
  the CPU. Agreement = 1 - normalized edit distance. When Surya's mean confidence is below 0.6 and Tesseract's
  is higher, Tesseract's text is used (``engine = tesseract``).
* A frame with fewer than 3 non-space characters gets empty text.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger("wele.vision")

SURYA_KEY = "ocr.surya"
TESSERACT_KEY = "ocr.tesseract"
TESSERACT_LANGS = "mal+eng"

SCRIPT_LANGUAGE = {"Latn": "en", "Deva": "hi", "Taml": "ta", "Mlym": "ml"}
_RANGES = {"Deva": (0x0900, 0x097F), "Taml": (0x0B80, 0x0BFF), "Mlym": (0x0D00, 0x0D7F)}
_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")


@dataclass(frozen=True)
class OcrParams:
    min_chars: int = 3
    mixed_script_share: float = 0.20
    malayalam_crosscheck_share: float = 0.30
    low_confidence: float = 0.6

    @classmethod
    def from_settings(cls, settings: Any) -> OcrParams:
        return cls(settings.ocr_min_chars, settings.ocr_mixed_script_share, settings.ocr_malayalam_crosscheck_share,
                   settings.ocr_low_confidence)


@dataclass
class Line:
    text: str
    bbox: list[float]
    confidence: float | None


@dataclass
class FrameOcr:
    engine: str
    lines: list[Line] = field(default_factory=list)
    full_text: str = ""
    language: str = "en"
    script: str = "Latn"
    cross_check: dict[str, Any] | None = None

    def as_artifact(self, frame_id: str) -> dict[str, Any]:
        return {
            "frame_id": frame_id, "engine": self.engine, "full_text": self.full_text, "language": self.language,
            "script": self.script, "cross_check": self.cross_check,
            "lines": [{"text": l.text, "bbox": [round(max(0.0, v), 1) for v in l.bbox],
                       "confidence": None if l.confidence is None else round(max(0.0, min(1.0, l.confidence)), 4)}
                      for l in self.lines],
        }


# Script and language ------------------------------------------------------------------------------------

def script_of(ch: str) -> str | None:
    if not unicodedata.category(ch).startswith(("L", "M")):
        return None
    code = ord(ch)
    for script, (low, high) in _RANGES.items():
        if low <= code <= high:
            return script
    if ch.isascii() or 0x00C0 <= code <= 0x024F:
        return "Latn"
    return None


def script_shares(text: str) -> dict[str, float]:
    counts: dict[str, int] = {}
    for ch in text:
        script = script_of(ch)
        if script is not None:
            counts[script] = counts.get(script, 0) + 1
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total else {}


def language_and_script(text: str, params: OcrParams) -> tuple[str, str]:
    shares = script_shares(text)
    if not shares:
        return "en", "Latn"
    major = [s for s, share in shares.items() if share >= params.mixed_script_share]
    if len(major) >= 2:
        return "mixed", "mixed"
    script = max(shares, key=lambda s: shares[s])
    return SCRIPT_LANGUAGE[script], script


def clean_text(text: str) -> str:
    """Surya can wrap text in formatting tags (``<b>``, ``<math>``); keep only the text."""
    return re.sub(r"[ \t]+", " ", _TAG.sub("", text)).strip()


def reading_order(lines: list[Line]) -> list[Line]:
    """Top to bottom; lines that overlap vertically by more than half form one row, read left to right."""
    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda l: (l.bbox[1], l.bbox[0])):
        top, bottom = line.bbox[1], line.bbox[3]
        if rows:
            row = rows[-1]
            r_top = min(l.bbox[1] for l in row)
            r_bottom = max(l.bbox[3] for l in row)
            overlap = min(bottom, r_bottom) - max(top, r_top)
            if overlap > 0.5 * min(bottom - top, r_bottom - r_top):
                row.append(line)
                continue
        rows.append([line])
    return [line for row in rows for line in sorted(row, key=lambda l: l.bbox[0])]


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def agreement(a: str, b: str) -> float:
    a, b = " ".join(a.split()), " ".join(b.split())
    longest = max(len(a), len(b))
    return 1.0 if longest == 0 else round(1.0 - edit_distance(a, b) / longest, 4)


def mean_confidence(lines: list[Line]) -> float:
    values = [l.confidence for l in lines if l.confidence is not None]
    return sum(values) / len(values) if values else 0.0


def build_frame(lines: list[Line], engine: str, params: OcrParams) -> FrameOcr:
    lines = [Line(clean_text(l.text), l.bbox, l.confidence) for l in lines]
    lines = reading_order([l for l in lines if l.text])
    text = "\n".join(l.text for l in lines)
    if len(re.sub(r"\s", "", text)) < params.min_chars:  # the empty-text rule
        return FrameOcr(engine)
    language, script = language_and_script(text, params)
    return FrameOcr(engine, lines, text, language, script)


def needs_crosscheck(frame: FrameOcr, params: OcrParams) -> bool:
    return script_shares(frame.full_text).get("Mlym", 0.0) >= params.malayalam_crosscheck_share


def apply_crosscheck(surya: FrameOcr, tesseract_lines: list[Line], params: OcrParams) -> FrameOcr:
    """R7: record the agreement; switch to Tesseract when Surya is unsure and Tesseract is surer."""
    tess = build_frame(tesseract_lines, "tesseract", params)
    check = {"engine": "tesseract", "agreement": agreement(surya.full_text, tess.full_text)}
    surya_conf = mean_confidence(surya.lines)
    if surya_conf < params.low_confidence and tess.full_text and mean_confidence(tess.lines) > surya_conf:
        tess.cross_check = check
        return tess
    surya.cross_check = check
    return surya


# Engines --------------------------------------------------------------------------------------------------

class SuryaMissing(Exception):
    pass


class OcrEngine(Protocol):
    def recognize(self, images: list[Any]) -> list[list[Line]]: ...
    def close(self) -> None: ...


class Tesseract(Protocol):
    def read(self, image: Any, langs: str) -> list[Line]: ...
    def version(self) -> str: ...


def surya_checkpoints() -> dict[str, str]:
    from surya.settings import settings

    return {"detection": settings.DETECTOR_MODEL_CHECKPOINT, "foundation": settings.FOUNDATION_MODEL_CHECKPOINT}


def surya_local_dirs() -> dict[str, Path]:
    from surya.settings import settings

    return {name: Path(settings.MODEL_CACHE_DIR) / ckpt.replace("s3://", "") for name, ckpt in surya_checkpoints().items()}


def surya_complete() -> bool:
    from surya.common.s3 import check_manifest

    return all(check_manifest(str(path)) for path in surya_local_dirs().values())


def surya_revision() -> str:
    """A stable revision for the Surya files: the package version and the two checkpoint names."""
    from importlib.metadata import version

    text = f"surya-ocr=={version('surya-ocr')}|" + "|".join(f"{k}={v}" for k, v in sorted(surya_checkpoints().items()))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class SuryaOcr:
    """Surya's text detection and recognition, loaded on the GPU. Never downloads: the files must be present."""

    def __init__(self, device: str = "cuda") -> None:
        if not surya_complete():
            raise SuryaMissing("The Surya OCR models are not downloaded. Run `wele setup models`.")
        import torch  # noqa: F401  (loads the CUDA libraries first)

        from wele.vision import surya_compat

        surya_compat.apply()
        from surya.detection import DetectionPredictor
        from surya.foundation import FoundationPredictor
        from surya.recognition import RecognitionPredictor

        self.foundation = FoundationPredictor(device=device)
        self.recognition = RecognitionPredictor(self.foundation)
        self.detection = DetectionPredictor(device=device)
        for predictor in (self.foundation, self.detection):
            surya_compat.repair_loaded(predictor.model)
        for predictor in (self.foundation, self.recognition, self.detection):
            try:
                predictor.disable_tqdm = True
            except Exception:
                pass

    def recognize(self, images: list[Any]) -> list[list[Line]]:
        results = self.recognition(images, det_predictor=self.detection, math_mode=False, sort_lines=False)
        out: list[list[Line]] = []
        for result in results:
            out.append([Line(line.text or "", [float(v) for v in line.bbox], float(line.confidence or 0.0))
                        for line in result.text_lines])
        return out

    def close(self) -> None:
        for name in ("recognition", "detection", "foundation"):
            setattr(self, name, None)
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            log.exception("Freeing Surya's VRAM failed")


class PyTesseract:
    def __init__(self, executable: Path | None) -> None:
        import pytesseract

        self._pt = pytesseract
        if executable is not None:
            pytesseract.pytesseract.tesseract_cmd = str(executable)

    def version(self) -> str:
        return str(self._pt.get_tesseract_version())

    def read(self, image: Any, langs: str) -> list[Line]:
        data = self._pt.image_to_data(image, lang=langs, output_type=self._pt.Output.DICT)
        rows: dict[tuple[int, int, int], list[int]] = {}
        for i, word in enumerate(data["text"]):
            if word and word.strip():
                rows.setdefault((data["block_num"][i], data["par_num"][i], data["line_num"][i]), []).append(i)
        lines: list[Line] = []
        for key in sorted(rows):
            idx = rows[key]
            confs = [float(data["conf"][i]) for i in idx if float(data["conf"][i]) >= 0]
            x0 = min(data["left"][i] for i in idx)
            y0 = min(data["top"][i] for i in idx)
            x1 = max(data["left"][i] + data["width"][i] for i in idx)
            y1 = max(data["top"][i] + data["height"][i] for i in idx)
            lines.append(Line(" ".join(data["text"][i].strip() for i in idx), [float(x0), float(y0), float(x1), float(y1)],
                              (sum(confs) / len(confs) / 100.0) if confs else None))
        return lines
