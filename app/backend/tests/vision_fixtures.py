"""Synthetic slides, motion frames and slide videos for the visual-analysis tests (no real media needed)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from test_stages import FFMPEG

H, W = 360, 640


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def slide(number: int, bullets: int = 3, *, size: tuple[int, int] = (W, H)) -> Image.Image:
    """A white slide with a title and ``bullets`` bullet lines; each ``number`` has its own layout and words."""
    width, height = size
    rng = np.random.default_rng(number)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    scale = width / W
    band = tuple(int(v) for v in rng.integers(20, 200, 3))
    top = int(rng.integers(0, 3)) * int(30 * scale)
    draw.rectangle([0, top, width, top + int(70 * scale)], fill=band)  # a title band whose colour and place differ per slide
    draw.text((int(30 * scale), top + int(15 * scale)), f"Lecture topic {number}: {'ABCDEFGH'[number % 8] * 3}",
              fill="white", font=_font(int(34 * scale)))
    indent = int((40 + 60 * (number % 3)) * scale)
    for b in range(bullets):
        y = top + int((110 + 60 * b) * scale)
        draw.ellipse([indent, y + int(8 * scale), indent + int(14 * scale), y + int(22 * scale)], fill="black")
        draw.text((indent + int(30 * scale), y), f"Point {b + 1} of slide {number} explains item {chr(65 + b)}",
                  fill="black", font=_font(int(26 * scale)))
    if number % 2:
        draw.rectangle([int(450 * scale), int(250 * scale), int(600 * scale), int(340 * scale)], outline="black", width=4)
    return image


def grey(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L").resize((W, H), Image.Resampling.BOX), dtype=np.uint8)


def motion(t: float, *, size: tuple[int, int] = (W, H)) -> Image.Image:
    """A frame of 'camera motion': a textured scene that moves a lot between frames 2 s apart."""
    width, height = size
    rng = np.random.default_rng(int(t * 1000))
    yy, xx = np.mgrid[0:height, 0:width]
    phase = t * 1.7
    base = 127 + 80 * np.sin(xx / 23.0 + phase * 3) * np.cos(yy / 17.0 - phase * 2)
    noise = rng.normal(0, 25, (height, width))
    array = np.clip(base + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([array, np.roll(array, 40, 1), np.roll(array, 80, 0)], axis=2))


def make_slide_video(path: Path, segments: list[tuple[Image.Image, float]], *, fps: int = 10, crf: int = 23,
                     audio: bool = False) -> Path:
    """An H.264 MP4 showing each image for its number of seconds (the ffmpeg concat demuxer)."""
    assert FFMPEG is not None
    folder = path.parent / f"{path.stem}_frames"
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, (image, seconds) in enumerate(segments):
        png = folder / f"s{i:04d}.png"
        image.save(png)
        lines += [f"file '{png.as_posix()}'", f"duration {seconds}"]
    lines.append(f"file '{(folder / f's{len(segments) - 1:04d}.png').as_posix()}'")
    listing = folder / "list.txt"
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing)]
    total = sum(s for _, s in segments)
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={total}"]
    cmd += ["-vf", f"fps={fps},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-t", str(total)]
    cmd += (["-c:a", "aac", "-shortest"] if audio else ["-an"]) + [str(path)]
    subprocess.run(cmd, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return path


NOTO = {
    "Latn": ["NotoSans-Regular.ttf"],
    "Deva": ["NotoSansDevanagari-Regular.ttf", "NotoSansDevanagari-Regular.otf"],
    "Taml": ["NotoSansTamil-Regular.ttf", "NotoSansTamil-Regular.otf"],
    "Mlym": ["NotoSansMalayalam-Regular.ttf", "NotoSansMalayalam-Regular.otf"],
}


def font_dirs() -> list[Path]:
    dirs = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts",
            Path("/usr/share/fonts/truetype/noto"), Path("/usr/share/fonts/opentype/noto")]
    media = os.environ.get("WELE_TEST_MEDIA_DIR")
    if media:
        dirs.insert(0, Path(media) / "fonts")
    return [d for d in dirs if d.is_dir()]


# Windows ships Nirmala UI, which covers Devanagari, Tamil and Malayalam; it stands in when Noto is not installed.
FALLBACK = {"Latn": ["arial.ttf"], "Deva": ["Nirmala.ttc"], "Taml": ["Nirmala.ttc"], "Mlym": ["Nirmala.ttc"]}


def noto_font(script: str) -> Path | None:
    """A Noto font for the script (``WELE_TEST_MEDIA_DIR/fonts``, the system fonts), else Nirmala UI, else None."""
    for names in (NOTO[script], FALLBACK[script]):
        for folder in font_dirs():
            for name in names:
                if (folder / name).is_file():
                    return folder / name
    return None


def text_image(lines: list[str], font: Path, *, size: tuple[int, int] = (1280, 720), point: int = 48) -> Image.Image:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    face = ImageFont.truetype(str(font), point)
    for i, line in enumerate(lines):
        draw.text((60, 60 + i * int(point * 1.8)), line, fill="black", font=face)
    return image


def template_slide(title: str, lines: list[str], *, size: tuple[int, int] = (1280, 720)) -> Image.Image:
    """Every slide on one template (blue title band, white body): only the words differ (ADR-0014)."""
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, size[0], 120], fill=(20, 60, 140))
    draw.text((50, 30), title, fill="white", font=_font(56))
    for i, text in enumerate(lines):
        draw.text((80, 180 + i * 90), f"- {text}", fill="black", font=_font(44))
    return image


TEMPLATE_DECK = [
    ("Gradient Descent", ["Start from a random point", "Step against the gradient", "Learning rate controls step size"]),
    ("Momentum", ["Keep a running velocity", "Smooths noisy gradients"]),
    ("Adam", ["Per-parameter step sizes", "Bias correction early on"]),
    ("Python example", ["def step(w, g, lr):", "    return w - lr * g"]),
]
