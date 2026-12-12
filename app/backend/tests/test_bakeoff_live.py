"""the bake-off's retrieval path on the fixture lecture with the real BGE-M3, IndicTrans2, reranker and
Qdrant. This proves the wiring (re-embedding the library's records into a scratch collection, the product's query shape,
reranking, scratch cleanup). It scores a 75-second synthetic lecture, so its numbers are not a language score.
Skipped when a model or Qdrant is missing."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest
from bakeoff import goldset, runner
from bakeoff.candidates import catalogue
from bakeoff.live import LiveBackends
from indexing_fixtures import seed_lecture
from qdrant_fixtures import QdrantServer, qdrant, qdrant_server  # noqa: F401  (fixtures)
from test_qa_live import MODELS, _services_or_skip  # noqa: F401

from wele import jobs
from wele.config import Settings, load_settings
from wele.storage.db import connect
from wele.storage.paths import PathResolver


@pytest.fixture
def settings(tmp_path: Path, qdrant: QdrantServer) -> Settings:  # noqa: F811
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=120,
                         worker_poll_interval_s=0.05, dev_allow_missing_stages=True, qdrant_url=qdrant.url)


def query(qid: str, text: str, qlang: str, vlang: str, start: float, end: float) -> goldset.Query:
    return goldset.Query(qid, text, qlang, "Gradient descent", vlang, [{"start": start, "end": end}])


def test_retrieval_candidates_on_the_fixture_lecture(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                     make_video: Callable[..., str], tmp_path: Path) -> None:
    _services_or_skip(settings)
    from wele.vectordb.register import register_indexing
    from wele.worker.runner import Worker
    from wele.worker.stages import StageRegistry

    registry = StageRegistry()
    register_indexing(registry)
    worker = Worker(settings, storage, registry=registry, worker_id="worker-bakeoff", sampler=None)
    video_id = make_video(title="Gradient descent")
    seed_lecture(storage, video_id)
    with closing(connect(storage.db_path)) as conn:
        job_id = jobs.create_rerun(conn, video_id, "pivot_translation")
    job = worker.lease_next_job()
    assert job is not None and job["job_id"] == job_id and worker.run_job(job) == "succeeded"

    queries = [query("q1", "What does the lecturer say about the learning rate?", "en", "en", 20.0, 24.5),
               query("q2", "सीखने की दर के बारे में क्या कहा गया है?", "hi", "en", 20.0, 24.5),
               query("q3", "When does the speaker say they will stop?", "en", "hi", 35.5, 39.5)]
    run_dir = tmp_path / "run"
    live = LiveBackends(settings, storage, run_dir)
    by_id = {c.id: c for c in catalogue()}
    try:
        results = {}
        for cid in ("bge-m3-hybrid", "bge-m3-dense", "rerank-on"):
            rows = live.retrieval(by_id[cid], queries, run_dir)
            assert [r["id"] for r in rows] == ["q1", "q2", "q3"] and not any(r.get("unresolved") for r in rows)
            results[cid] = rows
            print("LIVE", cid, [(r["id"], r["rank"]) for r in rows])
        base = results["bge-m3-hybrid"]
        assert base[0]["rank"] is not None and base[0]["rank"] <= 5  # same-language control
        assert sum(1 for r in base if r["rank"] is not None and r["rank"] <= 5) >= 2
        assert base[1]["pair"] == "hi→en"
        # An unknown video is reported as unresolved, not scored.
        stray = goldset.Query("q9", "x", "en", "No such video", "en", [{"start": 1.0, "end": 2.0}])
        rows = live.retrieval(by_id["bge-m3-hybrid"], [queries[0], stray], run_dir)
        assert [r.get("unresolved") for r in rows] == [None, True]
        result = runner._score_rows(by_id["bge-m3-hybrid"], rows, 1.0, {})
        assert result["metrics"]["questions"] == 1 and result["unresolved_questions"] == [{"id": "q9", "video": "No such video"}]
    finally:
        client = live._qa().qdrant()
        scratch = [name for name in client.request("GET", "/collections")["collections"] if name["name"].startswith("bakeoff_")]
        live.close()
        left = [n for n in client.request("GET", "/collections")["collections"] if n["name"].startswith("bakeoff_")]
        client.close()
    assert scratch and not left, "the scratch collections must be deleted"
