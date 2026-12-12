"""The bake-off runner (WF-07 section 4, steps 1-3).

It walks the candidate catalogue, runs each candidate against the gold set through a ``Backends`` object (the real one,
``bakeoff.live.LiveBackends``, reuses the pipeline's stage code and models; the tests pass fakes), scores the output and
writes everything to ``bakeoff/runs/<run_id>/``:

    run.json                          the run record: gold-set hashes, machine, candidates, status
    results/<candidate>__<decision>.json   metrics, cost and per-item rows of one candidate in one decision
    outputs/<candidate>__<decision>/...    the raw hypotheses (transcripts, OCR text)

A candidate whose assets or models are missing is recorded as ``skipped`` with the reason. Nothing is estimated.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from bakeoff import metrics
from bakeoff.candidates import Candidate, catalogue
from bakeoff.goldset import SCRIPT_CODE, FrameItem, GoldSet, SpeechClip, manifest_of

PAIR_GROUP = "pair"


class Skip(Exception):
    """A candidate cannot run here (a model or an asset is missing). The message says what to do."""


class AsrSession(Protocol):
    def transcribe(self, clip: SpeechClip, language: str) -> str: ...


class LidSession(Protocol):
    def chunk_languages(self, clip: SpeechClip) -> list[str]: ...


class OcrSession(Protocol):
    def read(self, item: FrameItem) -> str: ...


class Backends(Protocol):
    def asr(self, candidate: Candidate) -> AbstractContextManager[AsrSession]: ...
    def lid(self) -> AbstractContextManager[LidSession]: ...
    def ocr(self, candidate: Candidate) -> AbstractContextManager[OcrSession]: ...
    def telemetry(self, purpose: str) -> AbstractContextManager[dict[str, Any]]: ...
    def retrieval(self, candidate: Candidate, queries: list[Any], run_dir: Path) -> list[dict[str, Any]]: ...
    def qa(self, candidate: Candidate, queries: list[Any], run_dir: Path) -> list[dict[str, Any]]: ...
    def machine(self) -> dict[str, Any]: ...


@dataclass
class RunSummary:
    run_id: str
    run_dir: Path
    results: list[dict[str, Any]] = field(default_factory=list)

    def count(self, status: str) -> int:
        return sum(1 for r in self.results if r["status"] == status)


def new_run_id(now: datetime | None = None) -> str:
    return "run-" + (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in name)


def result_name(candidate: Candidate) -> str:
    return f"{_safe(candidate.id)}__{_safe(candidate.decision)}"


def _result(candidate: Candidate, status: str, reason: str | None = None, **extra: Any) -> dict[str, Any]:
    return {"candidate": candidate.id, "label": candidate.label, "kind": candidate.kind, "decision": candidate.decision,
            "baseline": candidate.baseline, "status": status, "reason": reason, **extra}


def _cost(seconds: float, audio_seconds: float, telemetry: dict[str, Any]) -> dict[str, Any]:
    return {"seconds": round(seconds, 2), "audio_seconds": round(audio_seconds, 2),
            "seconds_per_video_hour": round(seconds / audio_seconds * 3600, 1) if audio_seconds > 0 else None,
            "peak_vram_mb": telemetry.get("peak_vram_mb")}


# ASR ----------------------------------------------------------------------------------------------------------

def run_asr(candidate: Candidate, gold: GoldSet, backends: Backends, out_dir: Path) -> dict[str, Any]:
    language = candidate.decision.split(":", 1)[1]
    clips = [c for c in gold.speech if c.language == language]
    if not clips:
        return _result(candidate, "skipped", f"No gold speech clips for `{language}` (put clips and reference transcripts in bakeoff/gold/{language}/)")
    rows: list[dict[str, Any]] = []
    pipeline_language = "hi" if language == "mixed" else language
    started = time.perf_counter()
    with backends.telemetry(f"bakeoff asr {candidate.id} {language}") as telemetry, backends.asr(candidate) as session:
        for clip in clips:
            t0 = time.perf_counter()
            hypothesis = session.transcribe(clip, pipeline_language)
            took = time.perf_counter() - t0
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{clip.name}.txt").write_text(hypothesis, encoding="utf-8")
            reference = clip.reference_text()
            w, c = metrics.wer(reference, hypothesis), metrics.cer(reference, hypothesis)
            row: dict[str, Any] = {"clip": clip.name, "duration_s": clip.duration_s, "seconds": round(took, 2),
                                   "wer": w.rate, "cer": c.rate, "word_errors": w.errors, "words": w.reference_length,
                                   "char_errors": c.errors, "chars": c.reference_length}
            if language == "mixed":
                si = metrics.wer(reference, hypothesis, script_insensitive=True)
                row.update({"wer_script_insensitive": si.rate, "word_errors_script_insensitive": si.errors})
            rows.append(row)
    audio_s = sum(c.duration_s or 0.0 for c in clips)
    total = lambda key, ref: sum(r[key] for r in rows) / max(1, sum(r[ref] for r in rows))  # noqa: E731
    aggregate: dict[str, Any] = {"wer": total("word_errors", "words"), "cer": total("char_errors", "chars"),
                                 "clips": len(rows), "audio_seconds": round(audio_s, 1)}
    if language == "mixed":
        aggregate["wer_script_insensitive"] = total("word_errors_script_insensitive", "words")
    return _result(candidate, "ok", metrics=aggregate, rows=rows, cost=_cost(time.perf_counter() - started, audio_s, telemetry))


def run_lid(gold: GoldSet, backends: Backends) -> dict[str, Any]:
    candidate = Candidate("whisper-lid", "lid", "lid", "Whisper large-v3 language ID (per chunk)", baseline=True)
    clips = [c for c in gold.speech]
    if not clips:
        return _result(candidate, "skipped", "No gold speech clips")
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with backends.telemetry("bakeoff language id") as telemetry, backends.lid() as session:
        for clip in clips:
            detected = session.chunk_languages(clip)
            accepted = {"hi", "en", "mixed"} if clip.language == "mixed" else {clip.language}
            rows.append({"clip": clip.name, "language": clip.language, "chunks": len(detected),
                         "accuracy": (sum(1 for d in detected if d in accepted) / len(detected)) if detected else None})
    per_language: dict[str, float | None] = {}
    for language in sorted({r["language"] for r in rows}):
        group = [r for r in rows if r["language"] == language and r["chunks"]]
        total = sum(r["chunks"] for r in group)
        per_language[language] = sum(r["accuracy"] * r["chunks"] for r in group) / total if total else None
    return _result(candidate, "ok", metrics={"accuracy": per_language}, rows=rows,
                   cost=_cost(time.perf_counter() - started, sum(c.duration_s or 0.0 for c in clips), telemetry))


# OCR ----------------------------------------------------------------------------------------------------------

def run_ocr(candidate: Candidate, gold: GoldSet, backends: Backends, out_dir: Path) -> dict[str, Any]:
    script = candidate.decision.split(":", 1)[1]
    items = [f for f in gold.frames if f.script == script]
    if not items:
        return _result(candidate, "skipped", f"No gold frames for the {script} script (put images and reference text in bakeoff/frames/{script}/)")
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with backends.telemetry(f"bakeoff ocr {candidate.id} {script}") as telemetry, backends.ocr(candidate) as session:
        for item in items:
            text = session.read(item)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{item.name}.txt").write_text(text, encoding="utf-8")
            c = metrics.cer(item.reference_text(), text)
            rows.append({"frame": item.name, "cer": c.rate, "char_errors": c.errors, "chars": c.reference_length})
    chars = sum(r["chars"] for r in rows)
    aggregate = {"cer": (sum(r["char_errors"] for r in rows) / chars) if chars else None, "frames": len(rows), "script": SCRIPT_CODE[script]}
    return _result(candidate, "ok", metrics=aggregate, rows=rows, cost=_cost(time.perf_counter() - started, 0.0, telemetry)
                   | {"seconds_per_frame": round((time.perf_counter() - started) / len(rows), 3)})


# Retrieval and QA -----------------------------------------------------------------------------------------------

def run_retrieval(candidate: Candidate, gold: GoldSet, backends: Backends, run_dir: Path) -> dict[str, Any]:
    cross = [q for q in gold.queries]
    if not cross:
        return _result(candidate, "skipped", "No gold questions (put question files in bakeoff/queries/)")
    started = time.perf_counter()
    with backends.telemetry(f"bakeoff retrieval {candidate.id}") as telemetry:
        rows = backends.retrieval(candidate, cross, run_dir)
    return _score_rows(candidate, rows, time.perf_counter() - started, telemetry)


def _score_rows(candidate: Candidate, rows: list[dict[str, Any]], seconds: float, telemetry: dict[str, Any]) -> dict[str, Any]:
    unresolved = [r for r in rows if r.get("unresolved")]  # questions whose video is not Ready in the library: not scored
    rows = [r for r in rows if not r.get("unresolved")]
    if not rows:
        return _result(candidate, "skipped", "No gold question names a video that is Ready in the library")
    overall = metrics.retrieval_score([r["rank"] for r in rows])
    cross_rows = [r for r in rows if r["question_language"] != r["video_language"]]
    cross = metrics.retrieval_score([r["rank"] for r in cross_rows])
    per_pair = {k: {"recall_at_5": v.recall_at_5, "mrr": v.mrr, "questions": v.questions}
                for k, v in metrics.group_scores(rows, lambda r: r[PAIR_GROUP]).items()}
    aggregate = {"recall_at_5": overall.recall_at_5, "mrr": overall.mrr, "questions": overall.questions,
                 "cross_recall_at_5": cross.recall_at_5, "cross_mrr": cross.mrr, "cross_questions": cross.questions,
                 "per_pair": per_pair}
    return _result(candidate, "ok", metrics=aggregate, rows=rows, cost=_cost(seconds, 0.0, telemetry),
                   unresolved_questions=[{"id": r["id"], "video": r.get("video")} for r in unresolved])


def run_qa(candidate: Candidate, gold: GoldSet, backends: Backends, run_dir: Path) -> dict[str, Any]:
    if not gold.queries:
        return _result(candidate, "skipped", "No gold questions (put question files in bakeoff/queries/)")
    started = time.perf_counter()
    with backends.telemetry(f"bakeoff qa {candidate.id}") as telemetry:
        rows = backends.qa(candidate, gold.queries, run_dir)
    correct = [r["citation_correct"] for r in rows]
    languages = [r["answer_language_correct"] for r in rows if r.get("answer_language_correct") is not None]
    aggregate = {"questions": len(rows), "citation_accuracy": sum(correct) / len(correct) if correct else None,
                 "answer_language_correct": sum(languages) / len(languages) if languages else None,
                 "groundedness": "checked by hand on 20 answers (not automated)"}
    return _result(candidate, "ok", metrics=aggregate, rows=rows, cost=_cost(time.perf_counter() - started, 0.0, telemetry))


# The run --------------------------------------------------------------------------------------------------------

def run_bakeoff(root: Path, gold: GoldSet, backends: Backends, *, kinds: set[str] | None = None, candidate_ids: set[str] | None = None,
                live_qa: bool = False, run_id: str | None = None, echo: Callable[[str], None] = lambda _m: None) -> RunSummary:
    """Run every candidate that applies and write the run record. ``kinds`` limits the run to asr/ocr/embed/rerank/qa/lid."""
    run_id = run_id or new_run_id()
    run_dir = root / "runs" / run_id
    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    summary = RunSummary(run_id, run_dir)
    manifest = manifest_of(gold)
    record: dict[str, Any] = {"run_id": run_id, "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
                              "gold": {"set_sha256": manifest["set_sha256"], "file_count": manifest["file_count"],
                                       "files": manifest["files"], "notes": gold.notes, "problems": gold.problems},
                              "machine": backends.machine(), "status": "running", "candidates": []}
    (run_dir / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    def wanted(kind: str, candidate: Candidate | None = None) -> bool:
        return (kinds is None or kind in kinds) and (candidate is None or candidate_ids is None or candidate.id in candidate_ids)

    def record_result(candidate: Candidate, runner: Callable[[], dict[str, Any]]) -> None:
        echo(f"{candidate.kind:7} {candidate.decision:16} {candidate.id}")
        try:
            result = runner()
        except Skip as skip:
            result = _result(candidate, "skipped", str(skip))
        except Exception as error:  # noqa: BLE001  (one failing candidate must not lose the rest of the run)
            result = _result(candidate, "failed", f"{type(error).__name__}: {error}"[:500])
        (run_dir / "results" / f"{result_name(candidate)}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        summary.results.append(result)
        echo(f"        -> {result['status']}" + (f": {result['reason']}" if result.get("reason") else ""))

    if wanted("lid"):
        lid_candidate = Candidate("whisper-lid", "lid", "lid", "Whisper large-v3 language ID", baseline=True)
        record_result(lid_candidate, lambda: run_lid(gold, backends))
    for candidate in catalogue():
        if not wanted(candidate.kind, candidate):
            continue
        out_dir = run_dir / "outputs" / result_name(candidate)
        if candidate.kind == "asr":
            record_result(candidate, lambda c=candidate, o=out_dir: run_asr(c, gold, backends, o))
        elif candidate.kind == "ocr":
            record_result(candidate, lambda c=candidate, o=out_dir: run_ocr(c, gold, backends, o))
        elif candidate.kind in ("embed", "rerank"):
            record_result(candidate, lambda c=candidate: run_retrieval(c, gold, backends, run_dir))
        elif candidate.kind == "qa":
            if live_qa:
                record_result(candidate, lambda c=candidate: run_qa(c, gold, backends, run_dir))
            else:
                skipped = _result(candidate, "skipped", "Answer generation needs the running API, worker and Ollama: pass --live-qa")
                (run_dir / "results" / f"{result_name(candidate)}.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
                summary.results.append(skipped)
    record["candidates"] = [{"candidate": r["candidate"], "decision": r["decision"], "status": r["status"]} for r in summary.results]
    record["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    record["status"] = "complete" if summary.count("ok") else "nothing_measured"
    (run_dir / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return summary


def latest_run(root: Path) -> Path | None:
    """The newest run directory that measured something."""
    runs = sorted((p for p in (root / "runs").glob("run-*") if (p / "run.json").is_file()), key=lambda p: p.name, reverse=True)
    for path in runs:
        try:
            if json.loads((path / "run.json").read_text(encoding="utf-8")).get("status") == "complete":
                return path
        except (OSError, ValueError):
            continue
    return None


def load_results(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "results").glob("*.json"))]
    return record, results


def iter_ok(results: list[dict[str, Any]], kind: str) -> Iterator[dict[str, Any]]:
    return (r for r in results if r["kind"] == kind and r["status"] == "ok")
