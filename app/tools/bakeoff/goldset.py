"""The gold set (WF-07 section 1) in ``local-storage/bakeoff/``.

Layout inside the folders that ASSET_STORAGE_LAYOUT names::

    gold/<language>/<clip>.<wav|flac|mp3|m4a|ogg|opus|mp4|mkv|webm>   speech clip
    gold/<language>/<clip>.txt                                         its reference transcript
    gold/<language>/<clip>.segments.json                               optional: the reference with times (see export)
    frames/<script>/<frame>.<png|jpg|jpeg|webp>                         slide frame (script: latin|devanagari|tamil|malayalam)
    frames/<script>/<frame>.txt                                         its reference OCR text
    queries/*.json                                                      question -> expected timestamps

``language`` is ``en``, ``hi``, ``ta``, ``ml`` or ``mixed`` (the code-mixed clip). A query file holds a list, or
``{"queries": [...]}``; each query is ``{"id", "question", "question_language", "video", "video_language", "expected"}``
where ``video`` is a clip name (or a library video_id) and ``expected`` lists ``{"start", "end"}`` seconds
(or plain numbers, for a point in time).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".mp4", ".mkv", ".webm", ".mov", ".avi")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
SPEECH_LANGUAGES = ("en", "hi", "ta", "ml", "mixed")
SCRIPTS = ("latin", "devanagari", "tamil", "malayalam")
SCRIPT_CODE = {"latin": "Latn", "devanagari": "Deva", "tamil": "Taml", "malayalam": "Mlym"}
# WF-07 section 1: the size of a complete gold set. Smaller sets still run; they are reported as short.
TARGET_SPEECH_S = 600.0
TARGET_MIXED_S = 300.0
TARGET_FRAMES = 30
TARGET_QUERIES = 40
MANIFEST = "gold_manifest.json"


@dataclass
class SpeechClip:
    name: str
    language: str
    audio: Path
    reference: Path
    duration_s: float | None = None

    def reference_text(self) -> str:
        return self.reference.read_text(encoding="utf-8")


@dataclass
class FrameItem:
    name: str
    script: str
    image: Path
    reference: Path

    def reference_text(self) -> str:
        return self.reference.read_text(encoding="utf-8")


@dataclass
class Query:
    id: str
    question: str
    question_language: str
    video: str
    video_language: str
    expected: list[dict[str, float]]

    @property
    def pair(self) -> str:
        return f"{self.question_language}→{self.video_language}"


@dataclass
class GoldSet:
    root: Path
    speech: list[SpeechClip] = field(default_factory=list)
    frames: list[FrameItem] = field(default_factory=list)
    queries: list[Query] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # layout errors: a file without its reference, a bad query
    notes: list[str] = field(default_factory=list)  # a set that is smaller than the one WF-07 describes

    @property
    def empty(self) -> bool:
        return not (self.speech or self.frames or self.queries)

    def speech_seconds(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for clip in self.speech:
            out[clip.language] = out.get(clip.language, 0.0) + (clip.duration_s or 0.0)
        return out

    def frame_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for item in self.frames:
            out[item.script] = out.get(item.script, 0) + 1
        return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _duration(path: Path) -> float | None:
    try:
        import soundfile

        info = soundfile.info(str(path))
        return float(info.frames) / float(info.samplerate)
    except Exception:
        return None  # a video container or a format libsndfile cannot open: the runner measures it after FFmpeg


def _expected(raw: Any) -> list[dict[str, float]] | None:
    if not isinstance(raw, list) or not raw:
        return None
    out: list[dict[str, float]] = []
    for item in raw:
        if isinstance(item, (int, float)) and not isinstance(item, bool) and item >= 0:
            out.append({"start": float(item), "end": float(item)})
        elif isinstance(item, dict) and all(isinstance(item.get(k), (int, float)) for k in ("start", "end")) \
                and 0 <= item["start"] <= item["end"]:
            out.append({"start": float(item["start"]), "end": float(item["end"])})
        else:
            return None
    return out


def _load_queries(folder: Path, problems: list[str]) -> list[Query]:
    queries: list[Query] = []
    seen: set[str] = set()
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            problems.append(f"queries/{path.name}: not readable JSON ({error})")
            continue
        items = data.get("queries") if isinstance(data, dict) else data
        if not isinstance(items, list):
            problems.append(f"queries/{path.name}: expected a list of questions or {{\"queries\": [...]}}")
            continue
        for i, item in enumerate(items, 1):
            where = f"queries/{path.name} #{i}"
            if not isinstance(item, dict):
                problems.append(f"{where}: not an object")
                continue
            expected = _expected(item.get("expected"))
            missing = [k for k in ("id", "question", "question_language", "video", "video_language") if not str(item.get(k, "")).strip()]
            if missing:
                problems.append(f"{where}: missing {', '.join(missing)}")
            elif expected is None:
                problems.append(f"{where} ({item['id']}): `expected` must list timestamps (seconds) or {{start, end}} spans")
            elif str(item["id"]) in seen:
                problems.append(f"{where}: duplicate id {item['id']}")
            else:
                seen.add(str(item["id"]))
                queries.append(Query(str(item["id"]), str(item["question"]), str(item["question_language"]), str(item["video"]),
                                     str(item["video_language"]), expected))
    return queries


def scan(root: Path) -> GoldSet:
    """Read the gold set under ``root`` (``local-storage/bakeoff``) and check its layout. Never raises for a missing folder."""
    gold = GoldSet(root)
    speech_dir, frames_dir, queries_dir = root / "gold", root / "frames", root / "queries"
    for language in SPEECH_LANGUAGES:
        folder = speech_dir / language
        if not folder.is_dir():
            continue
        for audio in sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS):
            reference = audio.with_suffix(".txt")
            if not reference.is_file() or not reference.read_text(encoding="utf-8").strip():
                gold.problems.append(f"gold/{language}/{audio.name}: no reference transcript ({reference.name})")
                continue
            gold.speech.append(SpeechClip(audio.stem, language, audio, reference, _duration(audio)))
    for script in SCRIPTS:
        folder = frames_dir / script
        if not folder.is_dir():
            continue
        for image in sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
            reference = image.with_suffix(".txt")
            if not reference.is_file():
                gold.problems.append(f"frames/{script}/{image.name}: no reference OCR text ({reference.name})")
                continue
            gold.frames.append(FrameItem(image.stem, script, image, reference))
    if queries_dir.is_dir():
        gold.queries = _load_queries(queries_dir, gold.problems)
    _size_notes(gold)
    return gold


def _size_notes(gold: GoldSet) -> None:
    seconds = gold.speech_seconds()
    for language in ("en", "hi", "ta", "ml"):
        have = seconds.get(language, 0.0)
        if have < TARGET_SPEECH_S:
            gold.notes.append(f"Speech `{language}`: {have / 60:.1f} min of {TARGET_SPEECH_S / 60:.0f} min wanted")
    if seconds.get("mixed", 0.0) < TARGET_MIXED_S:
        gold.notes.append(f"Code-mixed clip: {seconds.get('mixed', 0.0) / 60:.1f} min of about {TARGET_MIXED_S / 60:.0f} min wanted")
    counts = gold.frame_counts()
    for script in SCRIPTS:
        if counts.get(script, 0) < TARGET_FRAMES:
            gold.notes.append(f"Frames `{script}`: {counts.get(script, 0)} of {TARGET_FRAMES} wanted")
    cross = sum(1 for q in gold.queries if q.question_language != q.video_language)
    if cross < TARGET_QUERIES:
        gold.notes.append(f"Cross-lingual questions: {cross} of {TARGET_QUERIES} wanted")


def manifest_of(gold: GoldSet) -> dict[str, Any]:
    """The hashes that freeze the gold set (WF-07 section 4, step 1): every file, by its path under ``bakeoff/``."""
    files: dict[str, str] = {}
    paths = [p for c in gold.speech for p in (c.audio, c.reference)] + [p for f in gold.frames for p in (f.image, f.reference)]
    paths += sorted((gold.root / "queries").glob("*.json")) if (gold.root / "queries").is_dir() else []
    for path in sorted(set(paths)):
        files[path.relative_to(gold.root).as_posix()] = sha256_file(path)
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(files.items())).encode()).hexdigest()
    return {"files": files, "set_sha256": combined, "file_count": len(files)}


def import_gold(root: Path, source: Path | None = None) -> tuple[GoldSet, dict[str, Any]]:
    """``wele bakeoff import``: with ``source``, copy a gold set laid out as above into ``root``; then check the layout,
    hash the files and write ``gold_manifest.json``. Existing files are never overwritten with different content."""
    if source is not None:
        if not source.is_dir():
            raise FileNotFoundError(f"{source} is not a folder")
        for part in ("gold", "frames", "queries"):
            for path in sorted((source / part).rglob("*")) if (source / part).is_dir() else []:
                if not path.is_file():
                    continue
                target = root / path.relative_to(source)
                if target.exists() and sha256_file(target) != sha256_file(path):
                    raise FileExistsError(f"{target} already exists with different content; the gold set is frozen. "
                                          "Remove it first if you mean to replace it.")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copy2(path, target)
    gold = scan(root)
    manifest = manifest_of(gold)
    if not gold.empty:
        (root / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return gold, manifest


def export_reference(root: Path, store: Any, video_id: str, language: str, name: str | None = None,
                     audio_path: Path | None = None) -> dict[str, Any]:
    """Export a video's effective transcript (ASR text with the I10 corrections applied) as a reference transcript, plus
    a copy of its ASR audio. The result still has to be checked against the audio by hand (WF-07 bias note)."""
    from wele.asr.transcript import effective_transcript

    if language not in SPEECH_LANGUAGES:
        raise ValueError(f"language must be one of {', '.join(SPEECH_LANGUAGES)}")
    transcript = effective_transcript(store, video_id)
    clip = name or video_id
    folder = root / "gold" / language
    folder.mkdir(parents=True, exist_ok=True)
    text_path = folder / f"{clip}.txt"
    if text_path.exists():
        raise FileExistsError(f"{text_path} already exists; the gold set is frozen.")
    segments = [s for s in transcript.segments if str(s.get("text", "")).strip()]
    text_path.write_text("\n".join(str(s["text"]).strip() for s in segments) + "\n", encoding="utf-8")
    (folder / f"{clip}.segments.json").write_text(json.dumps(
        [{"start": s["start"], "end": s["end"], "text": s["text"], "corrected": bool(s.get("corrected"))} for s in segments],
        ensure_ascii=False, indent=1), encoding="utf-8")
    copied = None
    if audio_path is not None and audio_path.is_file():
        copied = folder / f"{clip}.wav"
        if not copied.exists():
            shutil.copy2(audio_path, copied)
    corrected = sum(1 for s in segments if s.get("corrected"))
    return {"reference": str(text_path), "audio": str(copied) if copied else None, "segments": len(segments),
            "corrected_segments": corrected,
            "warning": None if corrected else "No segment has been corrected: this reference is the system's own output and "
                                            "favours the engine that produced it. Correct it against the audio first."}
