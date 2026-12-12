"""Fakes and a synthetic lecture for the Indexing stages.

* :class:`FakeTranslation` stands in for IndicTrans2: it answers in English, keeps the ``<IDn>`` placeholders, and
  checks it runs under the GPU lease. Sentences containing ``FAILME`` come back in Devanagari (a script failure).
* :class:`FakeEmbedder` stands in for BGE-M3: deterministic unit vectors and sparse weights from the text's words.
* :func:`seed_lecture` writes a 75 s lecture: an English opening, a Hindi middle with a mixed segment, an English
  close; three kept frames (slide changes at 25 s and 60 s), OCR and descriptions; plus the media files the audit
  checks.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import regex as re

from wele.asr.engines import ResolvedModel
from wele.embedding.bge_m3 import DIM, Embedding
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect
from wele.storage.paths import PathResolver

PLACEHOLDER = re.compile(r"<\s*ID\s*\d+\s*>")

SEGMENTS = [  # (start, end, language, text, engine)
    (0.0, 4.5, "en", "Welcome to the lecture.", "whisper"),
    (5.0, 9.5, "en", "Today we discuss gradient descent.", "whisper"),
    (10.0, 14.5, "en", "First the basic idea", "whisper"),
    (15.0, 19.5, "en", "of following the slope.", "whisper"),
    (20.0, 24.5, "en", "The learning rate matters a lot.", "whisper"),
    (25.5, 29.5, "hi", "अब हम एक उदाहरण देखते हैं", "indicconformer"),
    (30.0, 34.5, "hi", "यह बहुत आसान है", "indicconformer"),
    (35.5, 39.5, "hi", "हम 12:30 पर रुकेंगे", "indicconformer"),
    (40.0, 44.5, "hi", "ढलान के साथ नीचे चलते हैं", "indicconformer"),
    (45.0, 49.5, "mixed", "यह gradient_descent function है", "indicconformer"),
    (50.0, 54.5, "hi", "हर कदम छोटा होता है", "indicconformer"),
    (55.0, 59.5, "hi", "फिर हम रुक जाते हैं", "indicconformer"),
    (61.0, 65.0, "en", "Now the summary.", "whisper"),
    (66.0, 70.0, "en", "Thanks for listening.", "whisper"),
    (71.0, 73.0, "en", "Bye.", "whisper"),
]
DURATION = 75.0
FRAMES = [("kf_00001", 0.0, 25.0), ("kf_00002", 25.0, 60.0), ("kf_00003", 60.0, 75.0)]
OCR = {"kf_00001": ("en", "Latn", "Gradient Descent\nLecture 1"),
       "kf_00002": ("mixed", "mixed", "उदाहरण\nlearning_rate = 0.01"),
       "kf_00003": ("en", "Latn", "")}
DESCRIPTIONS = {"kf_00001": ("slide", "Title slide: \"Gradient Descent\", lecture 1."),
                "kf_00002": ("code", "Code example that sets the learning rate."),
                "kf_00003": ("slide", "Summary slide.")}
INDIC_EN_REF = "mt.indictrans2-indic-en@ac3daf0ecd37"
EMBED_REF = "embed.bge-m3@5617a9f61b02"


def _lease_held(worker: Any) -> bool:
    return worker.gpu.state().holder_kind is not None


class FakeTranslationEngine:
    model_ref = INDIC_EN_REF

    def __init__(self, owner: FakeTranslation) -> None:
        self.owner = owner

    def generate(self, inputs: Sequence[str], *, src: str, tgt: str, beam: int, max_tokens: int) -> list[str]:
        assert _lease_held(self.owner.worker), "translation ran without the GPU lease"
        self.owner.calls.append((src, tgt, len(inputs)))
        out = []
        for text in inputs:
            body = text.split(" ", 2)[2]
            self.owner.sentences.append(body)
            if "FAILME" in body:
                out.append("यह हिंदी में है और अनुवाद नहीं हुआ")
                continue
            holders = " ".join(PLACEHOLDER.findall(body))
            words = max(1, len(body) // 6)
            out.append(" ".join(["Meaning", *(["word"] * words), holders]).strip() + ".")
        return out

    def close(self) -> None:
        self.owner.closed += 1


class FakeTranslation:
    def __init__(self, worker: Any) -> None:
        self.worker = worker
        self.calls: list[tuple[str, str, int]] = []
        self.sentences: list[str] = []
        self.loads = 0
        self.closed = 0

    def resolve(self, model_key: str) -> ResolvedModel:
        return ResolvedModel(model_key, "ai4bharat/indictrans2-indic-en-1B", Path("."), "ac3daf0ecd37be3b6957764a9179ab2b07fa9d6a")

    def engine(self, model: ResolvedModel, *, device: str) -> FakeTranslationEngine:
        self.loads += 1
        return FakeTranslationEngine(self)


def fake_embedding(text: str) -> Embedding:
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    vector = np.random.default_rng(seed).standard_normal(DIM)
    vector /= np.linalg.norm(vector)
    words = sorted({int(hashlib.md5(w.lower().encode()).hexdigest()[:6], 16) % 250000 for w in re.findall(r"\w+", text)})
    return Embedding([float(x) for x in vector], words, [round(0.1 + (i % 7) / 20, 3) for i in range(len(words))])


class FakeEmbedder:
    model_ref = EMBED_REF

    def __init__(self, owner: FakeEmbedding | None) -> None:
        self.owner = owner

    def embed(self, texts: Sequence[str]) -> list[Embedding]:
        if self.owner is not None:
            if self.owner.worker is not None:
                assert _lease_held(self.owner.worker), "embedding ran without the GPU lease"
            self.owner.texts.extend(texts)
        return [fake_embedding(t) for t in texts]

    def close(self) -> None:
        if self.owner is not None:
            self.owner.closed += 1


class FakeEmbedding:
    def __init__(self, worker: Any) -> None:
        self.worker = worker
        self.texts: list[str] = []
        self.loads = 0
        self.closed = 0

    def resolve(self, model_key: str) -> ResolvedModel:
        return ResolvedModel(model_key, "BAAI/bge-m3", Path("."), "5617a9f61b028005a4858fdac845db406aefb181")

    def embedder(self, model: ResolvedModel, *, device: str) -> FakeEmbedder:
        self.loads += 1
        return FakeEmbedder(self)


def _touch(resolver: PathResolver, logical: str, data: bytes = b"x") -> None:
    path = resolver.physical(logical)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def seed_lecture(resolver: PathResolver, video_id: str, *, segments: Sequence[tuple[float, float, str, str, str]] = SEGMENTS,
                 with_frames: bool = True) -> dict[str, str]:
    """Write the upstream artifacts and media of a lecture for ``video_id`` (a row made by ``make_video``)."""
    store = ArtifactStore(resolver)
    original = f"local-storage/videos/{video_id}/source.mp4"
    playback = f"local-storage/videos/{video_id}/playback.mp4"
    content = f"video {video_id}".encode()  # the SHA-256 in the row matches the file, as for a real upload
    _touch(resolver, original, content)
    _touch(resolver, playback)
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("UPDATE videos SET duration_s = ?, has_audio = 1, playback_path = ?, playback_strategy = 'remux',"
                     " status = 'indexing', sha256 = ?, size_bytes = ? WHERE video_id = ?",
                     (DURATION, playback, hashlib.sha256(content).hexdigest(), len(content), video_id))
    store.write(video_id=video_id, artifact_type="probe", data={
        "duration_s": DURATION, "container": "mp4", "size_bytes": 1234,
        "video": {"codec": "h264", "width": 1280, "height": 720, "fps": 30.0},
        "audio": {"codec": "aac", "channels": 2, "sample_rate": 48000}, "playback_strategy": "remux"})
    from wele.asr.guards import segment_script

    segs = [{"segment_id": f"s_{i:05d}", "start": s, "end": e, "language": lang, "script": segment_script(lang, text),
             "text": text, "engine": engine, "confidence": 0.9} for i, (s, e, lang, text, engine) in enumerate(segments)]
    ids = {"asr": store.write(video_id=video_id, artifact_type="asr_segments", data={"segments": segs},
                              model_ref="asr.indicconformer-600m@3f9c2a1b7d4e").artifact_id}
    with closing(connect(resolver.db_path)) as conn:  # what asr and frame_gating set
        conn.execute("UPDATE videos SET segment_count = ?, frame_count = ? WHERE video_id = ?",
                     (len(segs), len(FRAMES) if with_frames else 0, video_id))
    if not with_frames:
        return ids
    frames = []
    for n, (frame_id, start, end) in enumerate(FRAMES, 1):
        image = f"local-storage/frames/{video_id}/{frame_id}_{int(start * 1000):09d}.png"
        thumb = f"local-storage/frames/{video_id}/thumbs/{frame_id}.webp"
        _touch(resolver, image)
        _touch(resolver, thumb)
        frames.append({"frame_id": frame_id, "capture_ts": start + 1.0, "span_start": start, "span_end": end, "image_ref": image,
                       "thumb_ref": thumb, "phash": f"{n:016x}", "ssim_to_previous": None if n == 1 else 0.5,
                       "origin": "scene" if n > 1 else "interval"})
    ids["frames"] = store.write(video_id=video_id, artifact_type="frames",
                                data={"gating": {"interval_s": 2.0, "scene_detector": "fake"}, "frames": frames}).artifact_id
    ocr_frames = [{"frame_id": fid, "engine": "surya", "full_text": text, "language": lang, "script": script,
                   "lines": [{"text": line, "bbox": [0, 10 * i, 100, 10 * i + 8], "confidence": 0.9}
                             for i, line in enumerate(text.split("\n")) if line],
                   "cross_check": None} for fid, (lang, script, text) in OCR.items()]
    ids["ocr"] = store.write(video_id=video_id, artifact_type="ocr", data={"frames": ocr_frames},
                             model_ref="ocr.surya@d93aaeb66ca3").artifact_id
    described = [{"frame_id": fid, "visual_kind": kind, "description_en": text, "quoted_terms": [],
                  "code_text": "learning_rate = 0.01" if kind == "code" else None} for fid, (kind, text) in DESCRIPTIONS.items()]
    ids["descriptions"] = store.write(video_id=video_id, artifact_type="visual_descriptions", data={"frames": described},
                                      model_ref="vlm.qwen3.5-9b@56671c2ab938").artifact_id
    return ids
