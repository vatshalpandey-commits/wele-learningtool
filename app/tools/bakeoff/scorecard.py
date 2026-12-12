"""``docs/quality/LANGUAGE_SCORECARD.md`` from the measured results of a bake-off run (WF-07 section 4, step 3).

The scorecard is written only from real results. With no complete run it is written as *pending*, with the list of
what is missing. A criterion that was measured on too little data says so instead of passing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bakeoff import candidates as cand
from bakeoff.goldset import TARGET_QUERIES, TARGET_SPEECH_S, scan
from bakeoff.runner import latest_run, load_results

PENDING_TITLE = "# Language Scorecard (I4)"


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def num(value: float | None, digits: int = 3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _find(results: list[dict[str, Any]], kind: str, decision: str, candidate: str | None = None, baseline: bool | None = None) -> dict[str, Any] | None:
    for r in results:
        if r["kind"] == kind and r["decision"] == decision and r["status"] == "ok" \
                and (candidate is None or r["candidate"] == candidate) and (baseline is None or r["baseline"] == baseline):
            return r
    return None


def ac4_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for language, (metric, target) in cand.AC4_TARGETS.items():
        base = _find(results, "asr", f"asr:{language}", baseline=True)
        if base is None:
            rows.append({"language": language, "metric": metric, "target": target, "value": None, "audio_s": None, "verdict": "pending",
                         "note": "not measured: no gold clip, or the engine was missing"})
            continue
        value = base["metrics"][metric]
        audio_s = base["metrics"]["audio_seconds"]
        if audio_s < TARGET_SPEECH_S:
            verdict, note = "not conclusive", f"only {audio_s / 60:.1f} min scored; AC-4 needs at least 10 min"
        else:
            verdict, note = ("pass" if value <= target else "fail"), ""
        rows.append({"language": language, "metric": metric, "target": target, "value": value, "audio_s": audio_s,
                     "verdict": verdict, "note": note, "wer": base["metrics"]["wer"], "cer": base["metrics"]["cer"],
                     "engine": base["label"]})
    return rows


def _pairs(result: dict[str, Any] | None) -> dict[str, float | None]:
    return {} if result is None else {k: v["recall_at_5"] for k, v in result["metrics"]["per_pair"].items()}


def _pair_mrr(result: dict[str, Any] | None) -> dict[str, float | None]:
    return {} if result is None else {k: v["mrr"] for k, v in result["metrics"]["per_pair"].items()}


def ac5_row(results: list[dict[str, Any]]) -> dict[str, Any]:
    base = _find(results, "embed", "embed", baseline=True)
    if base is None:
        return {"verdict": "pending", "note": "not measured: no gold questions, no running Qdrant, or the gold videos are not in the library"}
    m = base["metrics"]
    if m["cross_questions"] < TARGET_QUERIES:
        return {"verdict": "not conclusive", "value": m["cross_recall_at_5"], "questions": m["cross_questions"],
                "note": f"only {m['cross_questions']} cross-language questions; AC-5 needs at least {TARGET_QUERIES}"}
    return {"verdict": "pass" if m["cross_recall_at_5"] >= cand.AC5_RECALL else "fail", "value": m["cross_recall_at_5"],
            "questions": m["cross_questions"], "note": ""}


def recommendations(results: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    decisions = sorted({r["decision"] for r in results if r["kind"] in ("asr", "ocr") and r["status"] == "ok"})
    for decision in decisions:
        kind = "asr" if decision.startswith("asr:") else "ocr"
        base = _find(results, kind, decision, baseline=True)
        if base is None:
            continue
        metric = "wer" if kind == "asr" and decision.split(":")[1] in ("en", "hi", "mixed") else "cer"
        for r in results:
            if r["kind"] != kind or r["decision"] != decision or r["baseline"] or r["status"] != "ok":
                continue
            swap, gain = cand.swap_for_error(base["metrics"][metric], r["metrics"][metric])
            gain_text = "n/a" if gain is None else f"{gain * 100:+.1f}% relative"
            out.append(f"- **{decision}**: {r['label']} vs {base['label']}: {metric.upper()} {pct(r['metrics'][metric])} vs "
                       f"{pct(base['metrics'][metric])} ({gain_text}). " +
                       ("**Swap** (at least 10% better): write an ADR, then re-run the stage (I5)." if swap else "Keep the baseline."))
    base = _find(results, "embed", "embed", baseline=True)
    for r in results:
        if r["kind"] == "embed" and not r["baseline"] and r["status"] == "ok" and base is not None:
            swap, detail = cand.swap_for_embedding(base["metrics"]["cross_recall_at_5"], r["metrics"]["cross_recall_at_5"],
                                                   _pairs(base), _pairs(r))
            out.append(f"- **embeddings**: {r['label']} vs {base['label']}: {detail}. " +
                       ("**Swap**: write an ADR, then rebuild the index (I5)." if swap else "Keep the baseline."))
    off, on = _find(results, "rerank", "rerank", baseline=True), _find(results, "rerank", "rerank", "rerank-on")
    if off is not None and on is not None:
        default, detail = cand.rerank_default(off["metrics"]["mrr"], on["metrics"]["mrr"], _pair_mrr(off), _pair_mrr(on))
        out.append(f"- **reranking (I16)**: {detail}. " + ("Turn `rerank_enabled` on by default." if default else "Leave reranking off by default."))
    return out


def render(root: Path, run_dir: Path | None) -> str:
    gold = scan(root)
    if run_dir is None:
        return render_pending(gold)
    record, results = load_results(run_dir)
    lines = [PENDING_TITLE, "",
             f"- **Status:** measured. Run `{record['run_id']}` ({record.get('finished_at', record['started_at'])}).",
             f"- **Gold set:** {record['gold']['file_count']} files, SHA-256 `{record['gold']['set_sha256'][:16]}…` "
             "(per-file hashes are in the run record).",
             f"- **Machine:** {record['machine'].get('gpu', 'unknown GPU')}; {record['machine'].get('platform', '')}", ""]
    for note in record["gold"].get("notes", []):
        lines.append(f"> Gold set is short: {note}")
    for problem in record["gold"].get("problems", []):
        lines.append(f"> Gold set problem: {problem}")
    lines += ["", "## Acceptance verdicts", "", "| Criterion | Measured | Target | Verdict |", "|---|---|---|---|"]
    for row in ac4_rows(results):
        label = {"wer": "WER", "cer": "CER"}[row["metric"]]
        extra = f" ({row['note']})" if row.get("note") else ""
        lines.append(f"| AC-4 `{row['language']}` {label} | {pct(row['value'])} | ≤ {pct(row['target'])} | **{row['verdict']}**{extra} |")
    a5 = ac5_row(results)
    lines.append(f"| AC-5 cross-language Recall@5 | {num(a5.get('value'), 2)} over {a5.get('questions', 0)} questions | ≥ 0.80 | "
                 f"**{a5['verdict']}**" + (f" ({a5['note']})" if a5.get("note") else "") + " |")

    lines += ["", "## Speech recognition", "", "| Decision | Candidate | WER | CER | Audio | s per video-hour | Peak VRAM |", "|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in results if r["kind"] == "asr" and r["status"] == "ok"), key=lambda r: (r["decision"], not r["baseline"])):
        m, c = r["metrics"], r["cost"]
        extra = f" (script-insensitive WER {pct(m['wer_script_insensitive'])})" if "wer_script_insensitive" in m else ""
        lines.append(f"| {r['decision']} | {r['label']}{' (baseline)' if r['baseline'] else ''} | {pct(m['wer'])}{extra} | {pct(m['cer'])} | "
                     f"{m['audio_seconds'] / 60:.1f} min | {num(c['seconds_per_video_hour'], 0)} | {c['peak_vram_mb'] or '–'} MB |")
    lid = _find(results, "lid", "lid")
    if lid is not None:
        lines += ["", "**Language-ID accuracy per chunk:** " + ", ".join(f"`{k}` {pct(v)}" for k, v in lid["metrics"]["accuracy"].items())]

    lines += ["", "## OCR", "", "| Script | Engine | CER | Frames |", "|---|---|---|---|"]
    for r in sorted((r for r in results if r["kind"] == "ocr" and r["status"] == "ok"), key=lambda r: (r["decision"], not r["baseline"])):
        lines.append(f"| {r['decision'].split(':')[1]} | {r['label']}{' (baseline)' if r['baseline'] else ''} | {pct(r['metrics']['cer'])} | {r['metrics']['frames']} |")

    retrieval = [r for r in results if r["kind"] in ("embed", "rerank") and r["status"] == "ok"]
    if retrieval:
        lines += ["", "## Retrieval", "", "| Candidate | Recall@5 | MRR | Cross-language Recall@5 | Questions |", "|---|---|---|---|---|"]
        for r in retrieval:
            m = r["metrics"]
            lines.append(f"| {r['label']}{' (baseline)' if r['baseline'] else ''} | {num(m['recall_at_5'])} | {num(m['mrr'])} | "
                         f"{num(m['cross_recall_at_5'])} | {m['questions']} |")
        base = _find(results, "embed", "embed", baseline=True)
        if base is not None:
            lines += ["", "Baseline per language pair:", "", "| Pair | Recall@5 | MRR | Questions |", "|---|---|---|---|"]
            for pair, v in base["metrics"]["per_pair"].items():
                lines.append(f"| {pair} | {num(v['recall_at_5'])} | {num(v['mrr'])} | {v['questions']} |")
    qa = [r for r in results if r["kind"] == "qa" and r["status"] == "ok"]
    if qa:
        lines += ["", "## Answers", "", "| Model | Citation accuracy | Answer language correct | Groundedness |", "|---|---|---|---|"]
        for r in qa:
            m = r["metrics"]
            lines.append(f"| {r['label']} | {pct(m['citation_accuracy'])} | {pct(m['answer_language_correct'])} | by hand (20 answers) |")

    lines += ["", "## Swap recommendations", ""]
    lines += recommendations(results) or ["No challenger was measured against a baseline, so there is nothing to recommend yet."]
    skipped = [r for r in results if r["status"] != "ok"]
    if skipped:
        lines += ["", "## Not measured", "", "| Candidate | Decision | Status | Why |", "|---|---|---|---|"]
        lines += [f"| {r['label']} | {r['decision']} | {r['status']} | {r['reason']} |" for r in skipped]
    lines += ["", "Applied decisions are recorded in ADRs. After any model update, run the bake-off again (WF-07 step 5).", ""]
    return "\n".join(lines)


def render_pending(gold: Any) -> str:
    lines = [PENDING_TITLE, "", "- **Status:** ⏳ **Pending.** No bake-off run has measured anything yet, so this file reports no scores.",
             "- **Why:** the gold set is built from your own videos (WF-07 section 1) and is not on this PC yet.", "",
             "## What is needed", "",
             "1. Put the gold set in `local-storage/bakeoff/` (layout: `app/tools/bakeoff/goldset.py`), or lay it out in a folder and run "
             "`wele bakeoff import --source <folder>`.",
             "2. `wele bakeoff import` checks it and freezes its hashes.",
             "3. `wele bakeoff run`, then `wele bakeoff scorecard`.", "", "## What the gold set holds now", "",
             "| Part | Have | Wanted |", "|---|---|---|"]
    seconds = gold.speech_seconds()
    for language in ("en", "hi", "ta", "ml"):
        lines.append(f"| Speech `{language}` | {seconds.get(language, 0) / 60:.1f} min | 10 min |")
    lines.append(f"| Code-mixed clip | {seconds.get('mixed', 0) / 60:.1f} min | about 5 min |")
    counts = gold.frame_counts()
    for script in ("latin", "devanagari", "tamil", "malayalam"):
        lines.append(f"| Frames, {script} | {counts.get(script, 0)} | about 30 |")
    lines.append(f"| Cross-lingual questions | {sum(1 for q in gold.queries if q.question_language != q.video_language)} | about 40 |")
    for problem in gold.problems:
        lines.append(f"\n> Problem: {problem}")
    lines += ["", "## Targets this scorecard will judge", "", "| Criterion | Target |", "|---|---|"]
    lines += [f"| AC-4 `{lang}` {m.upper()} | ≤ {t * 100:.0f}% |" for lang, (m, t) in cand.AC4_TARGETS.items()]
    lines += ["| AC-5 cross-language Recall@5 | ≥ 0.80 |", ""]
    return "\n".join(lines)


def write_scorecard(root: Path, out: Path, run_dir: Path | None = None) -> tuple[Path, bool]:
    """Write the scorecard from ``run_dir`` (default: the newest complete run). Returns the file and whether it holds results."""
    run_dir = run_dir or latest_run(root)
    out.write_text(render(root, run_dir), encoding="utf-8")
    return out, run_dir is not None
