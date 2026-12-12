"""Transcript views in hi/ta/ml (AC-11): the cached artifact, the priority-200 job, the right model per source
language, segment IDs and times kept, and only corrected segments translated again. Fake IndicTrans2 engines."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wele.asr.engines import ModelMissing, ResolvedModel
from wele.config import Settings
from wele.contracts.validate import validate
from wele.multilingual.transcript_translation import register_translation
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.worker.runner import Worker
from wele.worker.stages import StageRegistry

JSON = {"content-type": "application/json"}
SEGMENTS = [
    {"segment_id": "s_00001", "start": 0.0, "end": 4.5, "language": "en", "script": "Latn", "text": "Welcome to the lecture today",
     "engine": "whisper", "confidence": 0.8},
    {"segment_id": "s_00002", "start": 5.0, "end": 9.5, "language": "hi", "script": "Deva", "text": "अब हम एक उदाहरण देखते हैं",
     "engine": "indicconformer", "confidence": None},
    {"segment_id": "s_00003", "start": 10.0, "end": 14.5, "language": "ml", "script": "Mlym", "text": "ഇത് വളരെ എളുപ്പമാണ്",
     "engine": "indicconformer", "confidence": None},
    {"segment_id": "s_00004", "start": 15.0, "end": 19.5, "language": "mixed", "script": "Deva", "text": "यह gradient_descent function है",
     "engine": "indicconformer", "confidence": None},
]
TARGET_WORD = {"hi": "अनुवाद", "ta": "மொழிபெயர்ப்பு", "ml": "വിവർത്തനം"}


class Engine:
    def __init__(self, owner: FakeTranslation, key: str) -> None:
        self.owner, self.key, self.model_ref = owner, key, f"{key}@{'a' * 12}"

    def generate(self, inputs: Sequence[str], *, src: str, tgt: str, beam: int, max_tokens: int) -> list[str]:
        assert self.owner.worker.gpu.state().holder_kind is not None, "translation ran without the GPU lease"
        out = []
        for text in inputs:
            body = text.split(" ", 2)[2]
            self.owner.calls.append((self.key, src, tgt, body))
            if "FAILME" in body:
                out.append("this stays in English")  # a script failure for a Devanagari/Tamil/Malayalam target
                continue
            holders = " ".join(re.findall(r"<\s*ID\s*\d+\s*>", body))
            out.append((" ".join([TARGET_WORD[tgt]] * max(1, len(body) // 8)) + " " + holders).strip())
        return out

    def close(self) -> None:
        self.owner.closed += 1


class FakeTranslation:
    def __init__(self, worker: Worker, missing: tuple[str, ...] = ()) -> None:
        self.worker, self.missing = worker, missing
        self.calls: list[tuple[str, str, str, str]] = []
        self.closed = 0

    def resolve(self, model_key: str) -> ResolvedModel:
        if model_key in self.missing:
            raise ModelMissing(f"{model_key} is not in the local model cache")
        return ResolvedModel(model_key, model_key, Path("."), "a" * 40)

    def engine(self, model: ResolvedModel, *, device: str) -> Engine:
        return Engine(self, model.model_key)


@pytest.fixture
def worker(settings: Settings, storage: PathResolver) -> Worker:
    registry = StageRegistry()
    register_translation(registry)
    made = Worker(settings, storage, registry=registry, worker_id="worker-test", sampler=None)
    made.translation_backends = FakeTranslation(made)  # type: ignore[attr-defined]
    return made


@pytest.fixture
def resolver(api_client: TestClient) -> PathResolver:
    return api_client.app.state.wele.resolver  # type: ignore[no-any-return,attr-defined]


@pytest.fixture
def video(make_video: Callable[..., str], resolver: PathResolver) -> str:
    video_id = make_video(status="ready", has_audio=1, primary_language="en", duration_s=60)
    ArtifactStore(resolver).write(video_id=video_id, artifact_type="asr_segments", data={"segments": SEGMENTS})
    return video_id


def get(client: TestClient, video_id: str, view: str) -> Any:
    return client.get(f"/api/v1/videos/{video_id}/transcript", params={"view": view})


def jobs(resolver: PathResolver, video_id: str) -> list[Any]:
    with closing(connect(resolver.db_path)) as conn:
        return conn.execute("SELECT * FROM jobs WHERE video_id = ? AND job_type = 'translate_transcript' ORDER BY created_at",
                            (video_id,)).fetchall()


def run_next(worker: Worker) -> str:
    job = worker.lease_next_job()
    assert job is not None and job["job_type"] == "translate_transcript"
    return worker.run_job(job)  # type: ignore[no-any-return]


def test_an_uncached_view_starts_one_job_at_priority_200(api_client: TestClient, resolver: PathResolver, video: str) -> None:
    response = get(api_client, video, "ml")
    assert response.status_code == 202, response.text
    body = response.json()
    validate("api.schema.json", "Transcript", body)
    assert (body["view"], body["status"]) == ("ml", "translating") and body["job_id"]
    assert [s["segment_id"] for s in body["segments"]] == ["s_00001", "s_00002", "s_00003", "s_00004"]  # the original meanwhile
    [job] = jobs(resolver, video)
    assert (job["job_id"], job["priority"], job["status"]) == (body["job_id"], 200, "queued")
    assert json.loads(job["params"]) == {"target": "ml"}
    assert get(api_client, video, "ml").json()["job_id"] == body["job_id"] and len(jobs(resolver, video)) == 1  # not queued twice
    assert get(api_client, video, "ta").json()["job_id"] != body["job_id"]  # another language is another job
    job_json = api_client.get(f"/api/v1/jobs/{body['job_id']}").json()
    validate("api.schema.json", "JobDetail", job_json)
    job_json = job_json.get("job", job_json)
    assert job_json["job_type"] == "translate_transcript" and job_json["priority"] == 200


def test_a_malayalam_transcript_can_be_read_in_hindi_with_the_same_ids_and_times(
        api_client: TestClient, worker: Worker, resolver: PathResolver, video: str) -> None:
    ml = SEGMENTS + []
    first = get(api_client, video, "hi").json()
    assert first["status"] == "translating"
    assert run_next(worker) == "succeeded"
    response = get(api_client, video, "hi")
    assert response.status_code == 200
    body = response.json()
    validate("api.schema.json", "Transcript", body)
    assert (body["status"], body["job_id"], body["view"]) == ("ready", None, "hi")
    # click-to-seek still works: the same segments, IDs and timestamps
    assert [(s["segment_id"], s["start"], s["end"], s["start_hms"]) for s in body["segments"]] == \
        [(s["segment_id"], s["start"], s["end"], "00:00:%02d" % int(s["start"])) for s in ml]
    by_id = {s["segment_id"]: s for s in body["segments"]}
    assert by_id["s_00001"]["text"].startswith(TARGET_WORD["hi"]) and by_id["s_00001"]["source_text"] == ml[0]["text"]
    assert by_id["s_00003"]["source_text"] == ml[2]["text"] and by_id["s_00003"]["language"] == "hi" and by_id["s_00003"]["script"] == "Deva"
    assert by_id["s_00002"]["text"] == ml[1]["text"] and by_id["s_00002"]["source_text"] is None  # already Hindi
    assert by_id["s_00004"]["text"] == ml[3]["text"] and by_id["s_00004"]["source_text"] is None  # mixed, mostly Hindi: kept
    # the translation artifact: variant hi, a line per translated segment with the original times
    data = ArtifactStore(resolver).read_data(video, "transcript_translation", "hi")
    assert data is not None and data["target_language"] == "hi"
    validate("stage_artifacts.schema.json", "transcript_translation", data)
    assert [(line["segment_id"], line["start"], line["end"]) for line in data["lines"]] == [(s["segment_id"], s["start"], s["end"]) for s in ml]


def test_the_model_follows_the_source_language(api_client: TestClient, worker: Worker, video: str) -> None:
    get(api_client, video, "ta")
    run_next(worker)
    calls = worker.translation_backends.calls  # type: ignore[attr-defined]
    by_model = {key: [c[3] for c in calls if c[0] == key] for key in {c[0] for c in calls}}
    assert set(by_model) == {"mt.indictrans2-en-indic", "mt.indictrans2-indic-indic"}
    assert by_model["mt.indictrans2-en-indic"] == ["Welcome to the lecture today"]  # English source: en-indic
    assert len(by_model["mt.indictrans2-indic-indic"]) == 3  # hi, ml and the mixed one, directly: no English step
    assert {(c[1], c[2]) for c in calls} == {("en", "ta"), ("hi", "ta"), ("ml", "ta")}  # the mixed line used its dominant language


def test_a_transcript_already_in_the_language_needs_no_job(api_client: TestClient, resolver: PathResolver,
                                                           make_video: Callable[..., str]) -> None:
    video_id = make_video(status="ready", has_audio=1)
    ArtifactStore(resolver).write(video_id=video_id, artifact_type="asr_segments", data={"segments": [SEGMENTS[1]]})
    response = get(api_client, video_id, "hi")
    assert response.status_code == 200 and response.json()["segments"][0]["text"] == SEGMENTS[1]["text"]
    assert jobs(resolver, video_id) == []


def test_after_a_correction_only_that_segment_is_translated_again(api_client: TestClient, worker: Worker, resolver: PathResolver,
                                                                   video: str) -> None:
    get(api_client, video, "hi")
    run_next(worker)
    backend = worker.translation_backends  # type: ignore[attr-defined]
    assert len(backend.calls) == 2  # en and ml (the Hindi and the mixed-Hindi segments keep their text)
    assert get(api_client, video, "hi").status_code == 200

    put = api_client.put(f"/api/v1/videos/{video}/transcript/segments/s_00003", content=json.dumps({"text": "ഇത് വളരെ എളുപ്പമല്ല"}), headers=JSON)
    assert put.status_code == 202, put.text
    again = get(api_client, video, "hi")
    assert again.status_code == 202 and again.json()["status"] == "translating"  # the cached view is out of date
    backend.calls.clear()
    assert run_next(worker) == "succeeded"
    assert len(backend.calls) == 1 and backend.calls[0][1] == "ml"  # one sentence, the corrected one
    body = get(api_client, video, "hi").json()
    assert body["status"] == "ready"
    changed = {s["segment_id"]: s for s in body["segments"]}["s_00003"]
    assert changed["corrected"] and changed["source_text"] == "ഇത് വളരെ എളുപ്പമല്ല"
    assert len(jobs(resolver, video)) == 2


def test_a_line_that_cannot_be_translated_keeps_its_original_text(api_client: TestClient, worker: Worker, resolver: PathResolver,
                                                                  make_video: Callable[..., str]) -> None:
    video_id = make_video(status="ready", has_audio=1)
    broken = {**SEGMENTS[0], "text": "FAILME please translate this"}
    ArtifactStore(resolver).write(video_id=video_id, artifact_type="asr_segments", data={"segments": [broken, SEGMENTS[2]]})
    get(api_client, video_id, "hi")
    assert run_next(worker) == "succeeded"
    first, second = get(api_client, video_id, "hi").json()["segments"]
    assert first["text"] == broken["text"] and first["source_text"] == broken["text"]  # no gap in the transcript
    assert second["text"].startswith(TARGET_WORD["hi"])
    with closing(connect(resolver.db_path)) as conn:
        warnings = conn.execute("SELECT data FROM job_events WHERE event_type = 'error' AND level = 'warning'").fetchall()
    assert any(json.loads(w["data"]).get("code") == "W_TRANSLATION_FAILED" for w in warnings)


def test_a_missing_model_fails_the_job_with_e_model_load(api_client: TestClient, worker: Worker, resolver: PathResolver,
                                                         video: str) -> None:
    worker.translation_backends.missing = ("mt.indictrans2-en-indic",)  # type: ignore[attr-defined]
    job_id = get(api_client, video, "ta").json()["job_id"]
    job = worker.lease_next_job()
    assert job is not None and worker.run_job(job) in ("failed", "queued")
    with closing(connect(resolver.db_path)) as conn:
        row = conn.execute("SELECT error_code FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    assert row["error_code"] == "E_MODEL_LOAD"


def test_progress_is_reported_per_batch(api_client: TestClient, worker: Worker, resolver: PathResolver, video: str) -> None:
    job_id = get(api_client, video, "ta").json()["job_id"]
    run_next(worker)
    with closing(connect(resolver.db_path)) as conn:
        stage = conn.execute("SELECT status, items_done, items_total FROM job_stages WHERE job_id = ?", (job_id,)).fetchone()
        events = conn.execute("SELECT event_type FROM job_events WHERE job_id = ?", (job_id,)).fetchall()
    assert stage["status"] == "succeeded" and stage["items_done"] == stage["items_total"]
    assert "stage_progress" in {e["event_type"] for e in events}
