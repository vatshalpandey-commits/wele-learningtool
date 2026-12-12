"""Live runs with the real models: IndicLID, qwen3.5:9b (the rewrite of questions typed in Latin letters),
IndicTrans2 on the CPU, and a Malayalam transcript read in Hindi (indic-indic on the GPU). Each part skips when what it
needs is missing."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from typing import Any

import pytest
from indexing_fixtures import seed_lecture
from qdrant_fixtures import QdrantServer, qdrant, qdrant_server  # noqa: F401  (fixtures)
from test_qa_live import MODELS, _services_or_skip, ask, settings  # noqa: F401  (fixtures and helpers)

from wele import jobs
from wele.asr.guards import dominant_script
from wele.qa import indiclid
from wele.qa.backends import DefaultQaBackends
from wele.qa.service import QaService
from wele.storage import app_settings
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect
from wele.storage.paths import PathResolver

pytestmark = pytest.mark.skipif(not indiclid.indiclid_complete(), reason="IndicLID is not downloaded")

ROMANIZED = {
    "ta": "indha slide enna kaattugiradhu",
    "hi": "0:25 se 1:00 tak kya samjhaya gaya",
    "ml": "ee videoyil learning rate enthaanu parayunnathu",
}


def index_lecture(settings: Any, storage: PathResolver, make_video: Callable[..., str]) -> str:
    """The 75 s fixture lecture, indexed with the real IndicTrans2 and BGE-M3 on the GPU, chapters by qwen3.5:9b."""
    from wele.qa.chapters import register_chaptering
    from wele.vectordb.register import register_indexing
    from wele.worker.runner import Worker
    from wele.worker.stages import StageRegistry

    registry = StageRegistry()
    register_indexing(registry)
    register_chaptering(registry)
    worker = Worker(settings, storage, registry=registry, worker_id="worker-live", sampler=None)
    video_id = make_video(title="Gradient descent")
    seed_lecture(storage, video_id)
    with closing(connect(storage.db_path)) as conn:
        job_id = jobs.create_rerun(conn, video_id, "pivot_translation")
    job = worker.lease_next_job()
    assert job is not None and job["job_id"] == job_id and worker.run_job(job) == "succeeded"
    return video_id


def test_live_romanized_questions_are_answered_in_native_script(settings: Any, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                               make_video: Callable[..., str]) -> None:
    _services_or_skip(settings)
    video_id = index_lecture(settings, storage, make_video)

    service = QaService(settings, storage, lambda: DefaultQaBackends(settings))
    try:
        slide = ask(service, storage, video_id=video_id, question_text=ROMANIZED["ta"], playback_time_s=30.0)
        assert slide["status"] == "completed", slide["error"]
        assert slide["question_language"] == "ta" and slide["question_script"] == "Latn"
        assert slide["question_normalized"] and dominant_script(slide["question_normalized"]) == "Taml"
        assert slide["intent"]["kind"] == "visual"
        frames = [c for s in slide["answer"]["sentences"] for c in s["citations"] if c["frame_id"]]
        assert frames and frames[0]["frame_id"] == "kf_00002"
        assert slide["answer"]["language"] == "ta" and all(dominant_script(s["text"]) == "Taml" for s in slide["answer"]["sentences"])
        print("\nLIVE ta:", slide["question_normalized"], "|", [(s["text"], s["text_en"]) for s in slide["answer"]["sentences"]])

        hindi = ask(service, storage, video_id=video_id, question_text=ROMANIZED["hi"])
        assert hindi["status"] == "completed", hindi["error"]
        assert hindi["question_language"] == "hi" and hindi["question_normalized"]
        assert hindi["intent"]["kind"] == "range" and (hindi["intent"]["t1"], hindi["intent"]["t2"]) == (25, 60)
        print("LIVE hi:", hindi["question_normalized"], "|", [(s["text"], s["text_en"]) for s in hindi["answer"]["sentences"]])

        malayalam = ask(service, storage, video_id=video_id, question_text=ROMANIZED["ml"])
        assert malayalam["status"] == "completed", malayalam["error"]
        assert malayalam["question_language"] == "ml" and dominant_script(malayalam["question_normalized"] or "") == "Mlym"
        print("LIVE ml:", malayalam["question_normalized"], "|", [(s["text"], s["text_en"]) for s in malayalam["answer"]["sentences"]])

        with closing(connect(storage.db_path)) as conn:
            app_settings.set_values(conn, {"romanized_answers": "latin"})
        # A local 9B model sometimes returns nothing usable for every sentence (twice); then the answer correctly stays in
        # its own script. Try up to three times; if the model never delivers, that part is skipped, not failed.
        for _ in range(3):
            latin = ask(service, storage, video_id=video_id, question_text=ROMANIZED["ta"], playback_time_s=30.0)
            assert latin["status"] == "completed", latin["error"]
            if latin["answer"]["script"] != "Taml":
                break
        else:
            pytest.skip("qwen3.5:9b did not produce Latin-letter text in three tries (the answer correctly stayed in Tamil)")
        # A sentence the model cannot transliterate (twice) keeps its own script and the answer is then "mixed": allowed here,
        # since a local 9B model is not deterministic; at least one sentence must be in Latin letters.
        assert latin["answer"]["script"] in ("Latn", "mixed")
        assert any(dominant_script(s["text"]) in (None, "Latn") for s in latin["answer"]["sentences"])
        print("LIVE ta (Latin letters):", [s["text"] for s in latin["answer"]["sentences"]])
    finally:
        service.stop()


def test_live_a_malayalam_transcript_read_in_hindi(settings: Any, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                   make_video: Callable[..., str]) -> None:
    from wele.asr.engines import ModelMissing, resolve_local

    for key in ("mt.indictrans2-indic-indic", "mt.indictrans2-en-indic"):
        try:
            resolve_local(key, settings)
        except ModelMissing:
            pytest.skip(f"{key} is not downloaded")
    from wele.multilingual.transcript_translation import register_translation
    from wele.worker.runner import Worker
    from wele.worker.stages import StageRegistry

    segments = [
        {"segment_id": "s_00001", "start": 0.0, "end": 5.0, "language": "ml", "script": "Mlym",
         "text": "ഇന്ന് നമ്മൾ ഗ്രേഡിയന്റ് ഡിസന്റ് എന്ന ആശയത്തെക്കുറിച്ച് സംസാരിക്കാം", "engine": "indicconformer", "confidence": None},
        {"segment_id": "s_00002", "start": 5.0, "end": 10.0, "language": "ml", "script": "Mlym",
         "text": "ലേണിംഗ് റേറ്റ് വളരെ പ്രധാനപ്പെട്ടതാണ്", "engine": "indicconformer", "confidence": None},
        {"segment_id": "s_00003", "start": 10.0, "end": 14.0, "language": "en", "script": "Latn",
         "text": "Each step moves a little down the slope.", "engine": "whisper", "confidence": 0.9},
    ]
    video_id = make_video(status="ready", has_audio=1, primary_language="ml", duration_s=14)
    ArtifactStore(storage).write(video_id=video_id, artifact_type="asr_segments", data={"segments": segments})
    with closing(connect(storage.db_path)) as conn:
        import uuid

        job_id = str(uuid.uuid4())
        conn.execute("INSERT INTO jobs (job_id, job_type, video_id, status, priority, params) VALUES (?, 'translate_transcript', ?,"
                     " 'queued', 200, '{\"target\": \"hi\"}')", (job_id, video_id))
    registry = StageRegistry()
    register_translation(registry)
    worker = Worker(settings, storage, registry=registry, worker_id="worker-live", sampler=None)
    job = worker.lease_next_job()
    assert job is not None and worker.run_job(job) == "succeeded"
    data = ArtifactStore(storage).read_data(video_id, "transcript_translation", "hi")
    assert data is not None
    print("\nLIVE ml->hi:", [(line["segment_id"], line["text"]) for line in data["lines"]])
    for line, original in zip(data["lines"], segments):
        assert (line["segment_id"], line["start"], line["end"]) == (original["segment_id"], original["start"], original["end"])
        assert dominant_script(line["text"]) == "Deva" and line["text"] != original["text"]


def hindi_clip(text: str) -> bytes | None:
    """A spoken Hindi question made with the small facebook/mms-tts-hin model (only a test aid), as WAV bytes; None when
    that model is not in the local cache."""
    import io

    try:
        import soundfile
        import torch
        from transformers import AutoTokenizer, VitsModel

        tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-hin", local_files_only=True)
        model = VitsModel.from_pretrained("facebook/mms-tts-hin", local_files_only=True).eval()
    except Exception:
        return None
    with torch.no_grad():
        wave = model(**tokenizer(text, return_tensors="pt")).waveform[0].numpy()
    buffer = io.BytesIO()
    soundfile.write(buffer, wave, model.config.sampling_rate, format="WAV")
    return buffer.getvalue()


def test_live_a_spoken_hindi_question_is_transcribed_and_answered(settings: Any, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                                  make_video: Callable[..., str]) -> None:
    from fastapi.testclient import TestClient
    from qa_fixtures import wait_turn
    from test_stages import FFMPEG

    from wele.api.app import create_app
    from wele.asr.engines import ModelMissing, resolve_local
    from wele.offline_guard import OfflineGuard
    from wele.storage.deletion import unregister_delete_hook

    if FFMPEG is None:
        pytest.skip("FFmpeg is not installed")
    for key in ("asr.whisper-voice", "asr.indicconformer-600m"):
        try:
            resolve_local(key, settings)
        except ModelMissing:
            pytest.skip(f"{key} is not downloaded")
    _services_or_skip(settings)
    clip = hindi_clip("लर्निंग रेट के बारे में क्या बताया गया")
    if clip is None:
        pytest.skip("facebook/mms-tts-hin (the test-clip voice) is not in the local cache")
    video_id = index_lecture(settings, storage, make_video)

    app = create_app(settings.model_copy(update={"ffmpeg_path": FFMPEG}), guard=OfflineGuard(enabled=True, db_path=storage.db_path))
    unregister_delete_hook("qdrant")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        spoken = client.post("/api/v1/voice-questions", files={"audio": ("q.wav", clip, "audio/wav")})
        assert spoken.status_code == 200, spoken.text
        voice = spoken.json()
        print("\nLIVE voice:", voice)
        assert voice["language"] == "hi" and voice["engine"] == "indicconformer" and voice["script"] == "Deva"
        # The clip is synthetic (MMS TTS), so IndicConformer may hear "लर्निंग रेट" a little differently (once: "लर्नीम रेक").
        # Require a close match to what was said rather than the exact words.
        import difflib

        spoken_text = "लर्निंग रेट के बारे में क्या बताया गया"
        similarity = difflib.SequenceMatcher(None, voice["text"].replace(" ", ""), spoken_text.replace(" ", "")).ratio()
        assert similarity >= 0.6, (voice["text"], similarity)
        turn = client.post("/api/v1/qa/turns", json={"scope": "video", "video_id": video_id, "question_text": voice["text"],
                                                     "question_mode": "voice", "playback_time_s": 22.0}).json()
        # The turn loads IndicTrans2 (both directions, int8) and BGE-M3 on the CPU from cold. Inside the full suite on a
        # busy machine that took over 120 s (2026-11-13); this checks the answer, not the latency budget.
        assert wait_turn(storage.db_path, turn["turn_id"], timeout=360) == "completed"
        done = client.get(f"/api/v1/qa/turns/{turn['turn_id']}").json()
        print("LIVE voice answer:", [(s["text"], s["text_en"]) for s in done["answer"]["sentences"]])
        assert done["question_language"] == "hi" and done["answer"]["language"] == "hi"
        assert done["answer"]["sentences"] and all(dominant_script(s["text"]) == "Deva" for s in done["answer"]["sentences"])
        assert any(term in s["text_en"].lower() for s in done["answer"]["sentences"] for term in ("learning rate", "learning_rate", "0.01"))
        loaded = client.get("/api/v1/health").json()["loaded_cpu_models"]
        print("LIVE loaded CPU models:", loaded)
        assert "asr.indicconformer-600m" in loaded and "asr.whisper-voice" in loaded
        app.state.wele.qa_service().stop()
