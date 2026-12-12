"""Fakes for answering questions: the CPU models, a scripted Ollama, and a Ready lecture in a real Qdrant.

* :class:`FakeLlm` stands in for Ollama. By default it answers from the evidence in the request: one sentence per
  PRIMARY item (or the first item), citing it. ``script`` replaces that with a list of replies (JSON objects or
  callables taking the request body), used in order; the last one repeats. ``stream`` sends the JSON in small
  pieces. Every call records whether the GPU lease was held, and at which priority.
* :class:`FakeQaBackends` returns the deterministic embedder of the indexing fixtures, a translator that tags its
  output (``[hi] ...``), a word-overlap reranker, a real Qdrant client and the fake LLM.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import regex as re
from indexing_fixtures import FakeEmbedder, FakeEmbedding, FakeTranslation, seed_lecture

from wele import jobs
from wele.qa.language import EnglishOnlyLid
from wele.storage.db import connect
from wele.vision.describe import VlmModel
from wele.worker.gpu_lease import GpuLease

DIGEST = "56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90"
EVIDENCE_LINE = re.compile(r"^(E\d+) \| ([^|]+) \| (\d\d:\d\d:\d\d)–(\d\d:\d\d:\d\d)(.*)$", re.MULTILINE)

PIVOTS = {  # what the fake translator returns for questions (X -> en)
    "15 सेकंड पर क्या बताया गया?": "What was explained at 15 seconds?",
    "0:25 से 1:00 तक क्या हुआ?": "What happened from 0:25 to 1:00?",
}


def evidence_keys(body: dict[str, Any]) -> list[dict[str, Any]]:
    content = body["messages"][-1]["content"]
    return [{"key": m[1], "type": m[2].strip(), "start": m[3], "end": m[4], "primary": "PRIMARY" in m[5]}
            for m in EVIDENCE_LINE.finditer(content)]


def default_reply(body: dict[str, Any]) -> dict[str, Any]:
    items = evidence_keys(body)
    if not items:
        cited = re.findall(r"E\d+", body["messages"][-1]["content"])
        if cited:  # the reduce step of map-reduce: cite what the window summaries cite
            return {"sentences": [{"text": "The lecture covers gradient descent step by step.", "citations": sorted(set(cited))}],
                    "insufficient_evidence": False}
        return {"sentences": [], "insufficient_evidence": True, "suggested_evidence": []}
    chosen = [i for i in items if i["primary"]] or items[:1]
    return {"sentences": [{"text": f"At {c['start'][3:]} the {c['type']} explains the topic.", "citations": [c["key"]]}
                          for c in chosen[:3]], "insufficient_evidence": False}


class FakeLlm:
    def __init__(self, db_path: Path | None = None, *, script: Sequence[Any] | None = None, models: Sequence[str] = ("qwen3.5:9b",
                 "qwen3.6:35b-a3b-coding"), chunk: int = 7) -> None:
        self.db_path = db_path
        self.script = list(script or [])
        self.models = list(models)
        self.chunk = chunk
        self.bodies: list[dict[str, Any]] = []
        self.lease_states: list[tuple[str | None, str | None]] = []
        self.streamed = 0
        # I14: what the rewrite of a romanized question returns (typed text -> (native, english)); None: not JSON
        self.rewrites: dict[str, tuple[str, str]] = {}
        self.rewrite_reply: Any = None
        self.latin: dict[str, str] = {}  # native sentence -> its Latin letters

    def find(self, name: str) -> VlmModel | None:
        return VlmModel(name, DIGEST) if name in self.models else None

    def _reply(self, body: dict[str, Any]) -> str:
        self.bodies.append(body)
        if self.db_path is not None:
            state = GpuLease(self.db_path, kind="api", holder_id="probe").state()
            self.lease_states.append((state.holder_kind, state.purpose))
        title = body.get("format", {}).get("title", "")
        if title.startswith("WeLe romanized question"):
            typed = body["messages"][-1]["content"]
            native, english = self.rewrites.get(typed, ("", ""))
            value = self.rewrite_reply if self.rewrite_reply is not None else {"native": native, "english": english}
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if title.startswith("WeLe romanized answer"):
            sentences = json.loads(body["messages"][-1]["content"])["sentences"]
            return json.dumps({"sentences": [self.latin.get(t, "latin " + " ".join(re.findall(r"\d+(?::\d+)*", t))) for t in sentences]}, ensure_ascii=False)
        if title.startswith("WeLe quiz") and not self.script:  # ADR-0019: one card per evidence item, up to the count asked
            keys = [e["key"] for e in evidence_keys(body)]
            return json.dumps({"items": [{"question": f"What is explained at {e['start'][3:]}?", "answer": f"The {e['type']} at {e['start'][3:]} explains the topic.",
                                         "citations": [e["key"]]} for e in evidence_keys(body)][:10]}, ensure_ascii=False) if keys else json.dumps({"items": []})
        if self.script:
            step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
            value = step(body) if callable(step) else step
        else:
            value = default_reply(body) if body.get("format", {}).get("title", "").startswith("WeLe answer") else {"t": None, "t1": None, "t2": None}
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

    def chat(self, body: dict[str, Any]) -> str:
        return self._reply(body)

    def stream(self, body: dict[str, Any]) -> Iterator[str]:
        self.streamed += 1
        text = self._reply(body)
        for i in range(0, len(text), self.chunk):
            yield text[i:i + self.chunk]


class FakeReranker:
    model_ref = "rerank.bge-reranker-v2-m3@953dc6f6f85a"

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls += 1
        words = {w.lower() for w in re.findall(r"\w+", query)}
        return [len(words & {w.lower() for w in re.findall(r"\w+", p)}) / (1 + len(words)) for p in passages]

    def close(self) -> None:
        pass


class FakeQaBackends:
    def __init__(self, qdrant_factory: Callable[[], Any], llm: FakeLlm, *, fail_translation: bool = False,
                 lid: Any = None) -> None:
        self.query_lid = lid or EnglishOnlyLid()
        self.qdrant_factory = qdrant_factory
        self.fake_llm = llm
        self.rerank = FakeReranker()
        self.fail_translation = fail_translation
        self.translations: list[tuple[str, str, list[str]]] = []
        self.closed = False

    def embedder(self) -> FakeEmbedder:
        return FakeEmbedder(None)

    def translate(self, sentences: Sequence[str], src: str, tgt: str) -> list[str | None]:
        self.translations.append((src, tgt, list(sentences)))
        if self.fail_translation and tgt != "en":
            return [None for _ in sentences]
        if tgt == "en":
            return [PIVOTS.get(s, "What is explained here?") for s in sentences]
        return [f"[{tgt}] {s}" for s in sentences]

    def reranker(self) -> FakeReranker:
        return self.rerank

    def qdrant(self) -> Any:
        return self.qdrant_factory()

    def llm(self) -> FakeLlm:
        return self.fake_llm

    def lid(self) -> Any:
        return self.query_lid

    def close(self) -> None:
        self.closed = True


def index_lecture(worker: Any, storage: Any, make_video: Callable[..., str], title: str = "Gradient descent", **seed: Any) -> str:
    """A Ready lecture (the 75 s fixture) indexed into the test Qdrant with the fake models."""
    video_id = make_video(title=title)
    seed_lecture(storage, video_id, **seed)
    with closing(connect(storage.db_path)) as conn:
        job_id = jobs.create_rerun(conn, video_id, "pivot_translation")
    job = worker.lease_next_job()
    assert job is not None and job["job_id"] == job_id
    assert worker.run_job(job) == "succeeded"
    return video_id


def make_worker(settings: Any, storage: Any, qdrant: Any, *, chaptering: bool = False, vision: Any = None) -> Any:
    from wele.vectordb.register import register_indexing
    from wele.worker.runner import Worker
    from wele.worker.stages import StageRegistry

    registry = StageRegistry()
    register_indexing(registry)
    if chaptering:
        from wele.qa.chapters import register_chaptering

        register_chaptering(registry)
    made = Worker(settings, storage, registry=registry, worker_id="worker-test", sampler=None)
    made.translation_backends = FakeTranslation(made)  # type: ignore[attr-defined]
    made.embedding_backends = FakeEmbedding(made)  # type: ignore[attr-defined]
    made.qdrant_factory = qdrant.client  # type: ignore[attr-defined]
    if vision is not None:
        made.vision_backends = vision  # type: ignore[attr-defined]
    return made


def wait_turn(db_path: Path, turn_id: str, timeout: float = 30.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with closing(connect(db_path)) as conn:
            row = conn.execute("SELECT status FROM qa_turns WHERE turn_id = ?", (turn_id,)).fetchone()
        if row is not None and row["status"] in ("completed", "failed"):
            return str(row["status"])
        time.sleep(0.05)
    raise AssertionError(f"turn {turn_id} did not finish")


def events(db_path: Path, turn_id: str) -> list[dict[str, Any]]:
    with closing(connect(db_path)) as conn:
        rows = conn.execute("SELECT event_type, message, data FROM job_events WHERE turn_id = ? ORDER BY event_id", (turn_id,)).fetchall()
    return [{"type": r["event_type"], "message": r["message"], "data": json.loads(r["data"] or "{}")} for r in rows]
