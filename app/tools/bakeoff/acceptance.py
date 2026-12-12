"""The acceptance suite: AC-1 ... AC-12 (ACCEPTANCE_CRITERIA.md, QA_VERIFICATION_CHECKLIST.md).

Each check returns a :class:`Check` with one of these results:

========  ==========================================================================================================
pass      measured, and the criterion is met
fail      measured, and the criterion is not met; ``detail`` gives the cause
pending   cannot be measured yet: an asset (a test video, a gold set), a service or a flag is missing; ``detail`` says which
manual    a step that stays with a person (airplane mode, killing the worker, watching Task Manager); ``detail`` says how
========  ==========================================================================================================

Nothing is guessed: a check that cannot run says so. The suite writes ``docs/quality/ACCEPTANCE_REPORT.md``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bakeoff import candidates as cand
from bakeoff import metrics, runner, scorecard
from bakeoff.apiclient import ApiClient, ApiDown, ApiError

PASS, FAIL, PENDING, MANUAL = "pass", "fail", "pending", "manual"
ASSET_IDS = ("V-EN", "V-HI", "V-TA", "V-ML", "V-MIX", "V-BIG", "V-NOAUDIO", "V-COPY", "V-REENC")
ACCEPTED_EXTENSIONS = ("mp4", "mkv", "mov", "webm", "avi")
POINT_S = 600.0  # "what is explained at 10:00"
RANGE_S = (720.0, 780.0)  # "summarize 12:00 to 13:00"
COMPLETE_MAX_S = 2.0  # AC-9


@dataclass
class Check:
    ac: str
    name: str
    status: str
    detail: str
    evidence: list[str] = field(default_factory=list)


@dataclass
class Context:
    settings: Any
    resolver: Any
    test_dir: Path  # C:\Users\vatsh\Videos\WeLe-Test
    bakeoff_root: Path
    api: ApiClient | None = None
    upload: bool = False  # allow checks that add videos to the library
    repo_root: Path = Path(".")
    echo: Callable[[str], None] = lambda _m: None
    run: Callable[..., Any] = subprocess.run  # replaced in the tests: the audit and the validator test run as subprocesses

    def asset(self, asset_id: str) -> Path | None:
        """The file in the test folder named after the asset (``V-EN.mp4``, ``V-EN lecture.mkv``, ...)."""
        if not self.test_dir.is_dir():
            return None
        pattern = re.compile(rf"^{re.escape(asset_id)}(?![A-Za-z0-9])", re.IGNORECASE)
        found = sorted(p for p in self.test_dir.iterdir() if p.is_file() and pattern.match(p.stem))
        return found[0] if found else None

    def need_api(self) -> ApiClient:
        if self.api is None or not self.api.reachable():
            raise _Pending("The WeLe API is not running. Start `wele-api` and `wele-worker` (with Qdrant and Ollama), then run again.")
        return self.api


class _Pending(Exception):
    pass


def _missing_assets(ctx: Context, *ids: str) -> list[str]:
    return [i for i in ids if ctx.asset(i) is None]


def _need_assets(ctx: Context, *ids: str) -> None:
    missing = _missing_assets(ctx, *ids)
    if missing:
        raise _Pending(f"Test asset(s) {', '.join(missing)} not found in {ctx.test_dir}. Name the files after the asset IDs "
                       "(QA_VERIFICATION_CHECKLIST, Test assets).")


def _need_upload(ctx: Context) -> None:
    if not ctx.upload:
        raise _Pending("This check adds videos to the library. Run with --upload to allow it.")


def _ready_videos(api: ApiClient) -> list[dict[str, Any]]:
    return [v for v in api.videos() if v["status"] == "ready"]


def _citations(turn: dict[str, Any]) -> list[dict[str, Any]]:
    answer = turn.get("answer") or {}
    return [c for s in answer.get("sentences", []) for c in s["citations"]]


# AC-1 -----------------------------------------------------------------------------------------------------------

def ac1_guard(ctx: Context) -> list[Check]:
    from wele.storage.db import connect

    with closing(connect(ctx.resolver.db_path)) as conn:
        allowed = conn.execute("SELECT COUNT(*) FROM network_events WHERE action = 'allowed'").fetchone()[0]
        blocked = conn.execute("SELECT COUNT(*) FROM network_events WHERE action = 'blocked'").fetchone()[0]
    detail = f"network_events: {allowed} allowed, {blocked} blocked."
    checks = [Check("AC-1", "No outbound connection was ever allowed (network_events)", PASS if allowed == 0 else FAIL,
                    detail + ("" if allowed == 0 else " An `allowed` row means something left the machine; see the Settings → Privacy list."))]
    if ctx.api is not None and ctx.api.reachable():
        guard = ctx.api.health().get("offline_guard", {})
        passed = bool(guard.get("enabled")) and guard.get("last_self_test_at") is not None
        checks.append(Check("AC-1", "Offline guard enabled and its self-test has run (GET /health)", PASS if passed else FAIL, json.dumps(guard)[:300]))
    else:
        checks.append(Check("AC-1", "Offline guard self-test (GET /health)", PENDING, "The WeLe API is not running."))
    checks.append(Check("AC-1", "Upload V-TA, ask in Tamil, with the network adapter disabled", MANUAL,
                        "Manual (checklist AC-1): `wele doctor`; airplane mode on; upload V-TA to Ready; ask in Tamil what is explained at 05:00; "
                        "screenshot the answer and export network_events."))
    return checks


# AC-2 / AC-9 ------------------------------------------------------------------------------------------------------

def ac2_formats(ctx: Context) -> list[Check]:
    from wele.storage.registration import ALLOWED_EXTENSIONS

    missing = [e for e in ACCEPTED_EXTENSIONS if e not in ALLOWED_EXTENSIONS]
    return [Check("AC-2", "MP4, MKV, MOV, WEBM and AVI are accepted", FAIL if missing else PASS,
                  f"missing: {', '.join(missing)}" if missing else f"accepted extensions include {', '.join(ACCEPTED_EXTENSIONS)}")]


def ac2_library(ctx: Context) -> list[Check]:
    api = ctx.need_api()
    count = len(api.videos())
    jobs = api.json("GET", "/jobs").get("items", [])
    return [Check("AC-2", "The library holds more than 10 videos", PASS if count > 10 else PENDING,
                  f"{count} videos in the library" + ("" if count > 10 else "; add the test assets and extra clips (QA checklist AC-2 step 2)")),
            Check("AC-2", "At least 3 uploads can queue at once", PENDING,
                  f"{sum(1 for j in jobs if j['status'] == 'queued')} queued now; shown by uploading V-HI, V-BIG and V-NOAUDIO together (--upload)")]


def ac2_uploads(ctx: Context) -> list[Check]:
    api = ctx.need_api()
    _need_upload(ctx)
    _need_assets(ctx, "V-HI", "V-BIG", "V-NOAUDIO")
    checks: list[Check] = []
    started: dict[str, tuple[dict[str, Any], float]] = {}
    for asset in ("V-HI", "V-BIG", "V-NOAUDIO"):
        path = ctx.asset(asset)
        assert path is not None
        ctx.echo(f"uploading {path.name} ({path.stat().st_size / 1e6:.0f} MB)")
        started[asset] = api.upload(path)
    for asset, (done, complete_s) in started.items():
        if done.get("video_id") is None:
            checks.append(Check("AC-2", f"{asset} reaches Ready", FAIL, f"the upload ended as {done.get('state')} (duplicate of an existing video?)"))
            continue
        video = api.wait_for(done["video_id"])
        detail = api.json("GET", f"/videos/{done['video_id']}")
        strategy = detail["media"]["playback_strategy"]
        ok = video["status"] == "ready"
        extra = ""
        if asset == "V-BIG":
            ok = ok and strategy in ("remux", "transcode")
            extra = f"; playback strategy {strategy} (the big HEVC file should be transcoded)"
        if asset == "V-HI":
            extra = f"; playback strategy {strategy} (an MKV should be remuxed)"
        if asset == "V-NOAUDIO":
            ok = ok and not detail["media"]["has_audio"] and video.get("languages", []) == []
            extra = "; no audio track, no transcript"
        checks.append(Check("AC-2", f"{asset} reaches Ready and plays", PASS if ok else FAIL,
                            f"status {video['status']}{extra}" + (f"; error {video['last_error']}" if video.get("last_error") else "")))
        checks.append(Check("AC-9", f"Upload complete call for {asset} takes under 2 s", PASS if complete_s < COMPLETE_MAX_S else FAIL,
                            f"{complete_s:.2f} s"))
    checks.append(Check("AC-2", "Browser tab memory stays under 1 GB during the V-BIG upload", MANUAL,
                        "Manual: watch the tab in Task Manager (the upload streams in chunks)."))
    return checks


# AC-3 ------------------------------------------------------------------------------------------------------------

def ac3_youtube(ctx: Context) -> list[Check]:
    api = ctx.need_api()
    _need_upload(ctx)
    urls_file = ctx.test_dir / "youtube.txt"
    if not urls_file.is_file():
        raise _Pending(f"{urls_file} not found. Put two lines in it: `public: <url>` and `bad: <url of a private or removed video>`.")
    urls = dict(re.findall(r"^(public|bad)\s*:\s*(\S+)", urls_file.read_text(encoding="utf-8"), re.MULTILINE | re.IGNORECASE))
    urls = {k.lower(): v for k, v in urls.items()}
    if "public" not in urls or "bad" not in urls:
        raise _Pending(f"{urls_file} needs both a `public:` and a `bad:` line.")
    checks: list[Check] = []
    good = api.json("POST", "/intakes/youtube", expect=(200, 202), json={"url": urls["public"]})
    video_id = good.get("video_id")
    if video_id is None:  # downloading: wait for the intake to register
        for _ in range(240):
            intake = api.json("GET", f"/intakes/{good['intake_id']}")
            if intake["video_id"] or intake["state"] in ("failed", "duplicate"):
                video_id = intake["video_id"]
                break
            time.sleep(2)
    video = api.wait_for(video_id) if video_id else {"status": "failed", "last_error": {"message": "the download never registered"}}
    checks.append(Check("AC-3", "A public YouTube URL reaches Ready (best effort: YouTube changes break yt-dlp)",
                        PASS if video["status"] == "ready" else FAIL, f"status {video['status']}" + (f"; {video.get('last_error')}" if video.get("last_error") else "")))
    bad = api.json("POST", "/intakes/youtube", expect=(200, 202), json={"url": urls["bad"]})
    final: dict[str, Any] = bad
    for _ in range(120):
        final = api.json("GET", f"/intakes/{bad['intake_id']}")
        if final["state"] in ("failed", "registered", "duplicate"):
            break
        time.sleep(2)
    code = (final.get("error") or {}).get("code")
    checks.append(Check("AC-3", "A private/removed URL ends as Failed with E_YT_UNAVAILABLE and a readable reason",
                        PASS if final["state"] == "failed" and code == "E_YT_UNAVAILABLE" and (final["error"].get("message") or "").strip() else FAIL,
                        f"state {final['state']}, code {code}, message {(final.get('error') or {}).get('message')!r}"))
    again = api.json("POST", "/intakes/youtube", expect=(200, 202), json={"url": urls["public"]})
    checks.append(Check("AC-3", "The same public URL again is a duplicate, resolved with no download",
                        PASS if again.get("state") == "duplicate" else FAIL, f"state {again.get('state')}"))
    return checks


# AC-4 / AC-5 ------------------------------------------------------------------------------------------------------

def ac4_ac5(ctx: Context) -> list[Check]:
    run_dir = runner.latest_run(ctx.bakeoff_root)
    if run_dir is None:
        return [Check("AC-4", "Transcription accuracy on the gold set", PENDING,
                      "No bake-off run has measured anything. Build the gold set (WF-07 section 1), then `wele bakeoff run`. "
                      "docs/quality/LANGUAGE_SCORECARD.md is marked pending."),
                Check("AC-5", "Cross-language Recall@5 ≥ 0.80 over 40 question pairs", PENDING, "Same: needs the gold questions and their videos in the library.")]
    _, results = runner.load_results(run_dir)
    checks = []
    for row in scorecard.ac4_rows(results):
        label = {"wer": "WER", "cer": "CER"}[row["metric"]]
        status = {"pass": PASS, "fail": FAIL}.get(row["verdict"], PENDING)
        checks.append(Check("AC-4", f"`{row['language']}` {label} ≤ {row['target'] * 100:.0f}%", status,
                            f"{scorecard.pct(row['value'])} on {(row['audio_s'] or 0) / 60:.1f} min" + (f" ({row['note']})" if row["note"] else ""),
                            [f"bakeoff run {run_dir.name}"]))
    five = scorecard.ac5_row(results)
    checks.append(Check("AC-5", f"Cross-language Recall@5 ≥ {cand.AC5_RECALL}", {"pass": PASS, "fail": FAIL}.get(five["verdict"], PENDING),
                        f"{scorecard.num(five.get('value'), 2)} over {five.get('questions', 0)} questions" + (f" ({five['note']})" if five.get("note") else ""),
                        [f"bakeoff run {run_dir.name}"]))
    checks.append(Check("AC-5", "Spot-check: ask in English about V-TA and in Hindi about V-EN", MANUAL, "Manual: the answers must cite the right segments."))
    return checks


# AC-6 / AC-7 ------------------------------------------------------------------------------------------------------

def _hms(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def ac6_timestamps(ctx: Context) -> list[Check]:
    api = ctx.need_api()
    by_language: dict[str, dict[str, Any]] = {}
    for video in _ready_videos(api):
        if (video.get("duration_s") or 0) >= RANGE_S[1] + 1 and video.get("primary_language") in ("en", "hi", "ta", "ml"):
            by_language.setdefault(video["primary_language"], video)
    if not by_language:
        raise _Pending("No Ready video longer than 13:00 with a detected language. Add V-EN, V-HI, V-TA and V-ML (QA checklist).")
    checks: list[Check] = []
    for language, video in sorted(by_language.items()):
        point = api.ask(video["video_id"], f"What is explained at {_hms(POINT_S)}?")
        cited = _citations(point)
        near = [c for c in cited if c["start"] <= POINT_S + metrics.HIT_WINDOW_S and c["end"] >= POINT_S - metrics.HIT_WINDOW_S]
        checks.append(Check("AC-6", f"`{language}`: a point-in-time question cites records within ±15 s of 10:00",
                            PASS if point["status"] == "completed" and cited and near else FAIL,
                            f"{len(near)} of {len(cited)} citations near 10:00; status {point['status']}" +
                            (f"; error {point['error']}" if point.get("error") else ""), [f"turn {point['turn_id']}"]))
        span = api.ask(video["video_id"], f"Summarize {_hms(RANGE_S[0])} to {_hms(RANGE_S[1])}")
        cited = _citations(span)
        outside = [c for c in cited if c["end"] < RANGE_S[0] - 1e-6 or c["start"] > RANGE_S[1] + 1e-6]
        checks.append(Check("AC-6", f"`{language}`: a range question cites only records inside 12:00-13:00",
                            PASS if span["status"] == "completed" and cited and not outside else FAIL,
                            f"{len(outside)} of {len(cited)} citations outside the range; status {span['status']}", [f"turn {span['turn_id']}"]))
    checks.append(Check("AC-6", "Clicking a citation lands the player within 1 s", MANUAL,
                        "Automated by the Playwright test (`npm run e2e`, run with --e2e); the checklist adds a manual spot-check."))
    return checks


def ac7_visual(ctx: Context) -> list[Check]:
    api = ctx.need_api()
    candidates = [v for v in _ready_videos(api) if (v.get("duration_s") or 0) > 330]
    if not candidates:
        raise _Pending("No Ready slide video longer than 5:30 in the library (V-EN or V-ML).")
    video = candidates[0]
    checks = []
    for text in ("Explain the slide shown at 05:00", "What does the diagram at 05:00 represent?"):
        turn = api.ask(video["video_id"], text)
        frames = [c for c in _citations(turn) if c.get("frame_id")]
        checks.append(Check("AC-7", f"{text!r} cites a frame", PASS if turn["status"] == "completed" and frames else FAIL,
                            f"{len(frames)} frame citation(s); intent {turn.get('intent')}; status {turn['status']}", [f"turn {turn['turn_id']}"]))
    checks.append(Check("AC-7", "Look closer sends the stored frame image to the model", MANUAL,
                        "Manual: press Look closer and check `qa_turns.intent` and the request log."))
    return checks


def ac7_validator(ctx: Context) -> list[Check]:
    done = ctx.run([sys.executable, "-m", "pytest", "-q", "-x", "tests/test_qa_citations.py", "-p", "no:cacheprovider"],
                   cwd=ctx.repo_root / "app" / "backend", capture_output=True, text=True, timeout=600)
    tail = (done.stdout.strip().splitlines() or ["no output"])[-1]
    return [Check("AC-7", "The citation validator test: no visual claim goes out without a frame citation (tests/test_qa_citations.py)",
                  PASS if done.returncode == 0 else FAIL, tail)]


# AC-8 ---------------------------------------------------------------------------------------------------------------

def ac8_duplicate(ctx: Context) -> list[Check]:
    api = ctx.need_api()
    _need_upload(ctx)
    _need_assets(ctx, "V-EN", "V-COPY")
    en, copy = ctx.asset("V-EN"), ctx.asset("V-COPY")
    assert en is not None and copy is not None
    first, _ = api.upload(en)
    if first.get("video_id"):
        api.wait_for(first["video_id"])
    jobs_before = len(api.json("GET", "/jobs").get("items", []))
    done, seconds = api.upload(copy)
    jobs_after = len(api.json("GET", "/jobs").get("items", []))
    ok = done.get("state") == "duplicate" and done.get("job_id") is None and jobs_after == jobs_before
    return [Check("AC-8", "Uploading V-COPY returns the existing video instantly, with no new job", PASS if ok else FAIL,
                  f"state {done.get('state')}, job {done.get('job_id')}, jobs {jobs_before} -> {jobs_after}, complete call {seconds:.2f} s"),
            Check("AC-8", "The GPU stays idle during the duplicate upload", MANUAL, "Manual: watch the GPU panel.")]


# AC-9 ---------------------------------------------------------------------------------------------------------------

def ac9_manual(ctx: Context) -> list[Check]:
    return [Check("AC-9", "The upload's complete call takes under 2 s", PENDING if not ctx.upload else MANUAL,
                  "Measured in the AC-2 and AC-8 upload checks (run with --upload)."),
            Check("AC-9", "Killing wele-worker during Transcribing resumes the job at Transcribing", MANUAL,
                  "Manual: end the process, start it again; the job resumes at the asr stage and statuses keep streaming."),
            Check("AC-9", "Stopping Ollama during Analyzing Frames fails with E_OLLAMA_UNAVAILABLE, then retries once Ollama is back", MANUAL,
                  "Manual: stop and start Ollama; check the job list and the event export.")]


# AC-10 --------------------------------------------------------------------------------------------------------------

def ac10_audit(ctx: Context) -> list[Check]:
    done = ctx.run([sys.executable, "-c", "from wele.cli import main; main()", "audit"], cwd=ctx.repo_root / "app" / "backend",
                   capture_output=True, text=True, timeout=1800)
    lines = (done.stdout + done.stderr).strip().splitlines()
    summary = " | ".join(lines[-4:])[:400]
    if done.returncode == 2:
        raise _Pending(summary or "`wele audit` could not run: Qdrant is not reachable, or there is no index yet.")
    return [Check("AC-10", "`wele audit`: 100% of points valid and the counts match the records artifacts",
                  PASS if done.returncode == 0 else FAIL, summary)]


# AC-11 --------------------------------------------------------------------------------------------------------------

def ac11_voice(ctx: Context) -> list[Check]:
    api = ctx.need_api()
    folder = ctx.test_dir / "voice"
    clips = {lang: next(iter(sorted(folder.glob(f"{lang}.*"))), None) for lang in ("en", "hi", "ta", "ml")} if folder.is_dir() else {}
    missing = [lang for lang in ("en", "hi", "ta", "ml") if not clips.get(lang)]
    if missing:
        raise _Pending(f"Spoken-question clips for {', '.join(missing)} not found. Record one short question per language in {folder} "
                       "(`en.webm`, `hi.webm`, `ta.webm`, `ml.webm`; any audio format).")
    videos = _ready_videos(api)
    if not videos:
        raise _Pending("No Ready video to ask about.")
    checks = []
    for lang, clip in clips.items():
        assert clip is not None
        response = api.call("POST", "/voice-questions", files={"audio": (clip.name, clip.read_bytes())}, data={"language_pin": lang})
        if response.status_code != 200:
            checks.append(Check("AC-11", f"`{lang}` spoken question is transcribed", FAIL, f"HTTP {response.status_code}: {response.text[:200]}"))
            continue
        text = response.json()["text"]
        turn = api.ask(videos[0]["video_id"], text, question_mode="voice", language_pin=lang)
        checks.append(Check("AC-11", f"`{lang}` spoken question is transcribed and answered", PASS if turn["status"] == "completed" else FAIL,
                            f"transcribed {text!r}; answer status {turn['status']}", [f"turn {turn['turn_id']}"]))
    return checks


def ac11_translation(ctx: Context) -> list[Check]:
    api = ctx.need_api()
    source = next((v for v in _ready_videos(api) if v.get("primary_language") in ("ta", "ml")), None)
    if source is None:
        raise _Pending("No Ready Tamil or Malayalam video to translate (V-TA or V-ML).")
    original = api.json("GET", f"/videos/{source['video_id']}/transcript")
    translated: dict[str, Any] = {}
    for _ in range(180):
        response = api.call("GET", f"/videos/{source['video_id']}/transcript", params={"view": "hi"})
        translated = response.json()
        if response.status_code == 200 and translated.get("status") == "ready":
            break
        time.sleep(5)
    else:
        return [Check("AC-11", "The Hindi transcript view keeps each segment's original timestamps", FAIL, "the translation did not finish in 15 minutes")]
    a = [(s["start"], s["end"]) for s in original["segments"]]
    b = [(s["start"], s["end"]) for s in translated["segments"]]
    return [Check("AC-11", "The Hindi transcript view keeps each segment's original timestamps", PASS if a == b else FAIL,
                  f"{len(a)} original and {len(b)} translated segments" + ("" if a == b else "; the times differ"))]


# AC-12 --------------------------------------------------------------------------------------------------------------

def ac12_scope(ctx: Context) -> list[Check]:
    api = ctx.need_api()
    videos = _ready_videos(api)
    if not videos:
        raise _Pending("No Ready video in the library.")
    summary = api.ask(videos[0]["video_id"], "Summarize this video")
    chapter_cites = [c for c in _citations(summary) if c.get("kind") == "chapter"]
    scoped = {c["video_id"] for c in _citations(summary)} <= {videos[0]["video_id"]}
    checks = [Check("AC-12", "A summary question answers from the selected video, from chapters (I15), with citations",
                    PASS if summary["status"] == "completed" and chapter_cites and scoped else FAIL,
                    f"{len(chapter_cites)} chapter citation(s); only the selected video cited: {scoped}; {summary.get('latency_ms')} ms",
                    [f"turn {summary['turn_id']}"])]
    if len(videos) < 2:
        checks.append(Check("AC-12", "Library scope returns results labelled by video, at most 3 per video", PENDING, "Needs at least 2 Ready videos."))
        return checks
    library = api.ask(None, "Which videos talk about gradient descent?", scope="library")
    cites = _citations(library)
    per_video: dict[str, int] = {}
    for c in cites:
        per_video[c["video_id"]] = per_video.get(c["video_id"], 0) + 1
    labelled = all(c.get("video_title") for c in cites)
    checks.append(Check("AC-12", "Library scope returns results labelled by video, at most 3 per video",
                        PASS if library["status"] == "completed" and cites and labelled and max(per_video.values()) <= 3 else FAIL,
                        f"{len(per_video)} video(s), per-video counts {sorted(per_video.values(), reverse=True)}, labelled: {labelled}",
                        [f"turn {library['turn_id']}"]))
    return checks


def e2e(ctx: Context) -> list[Check]:
    """The Playwright flow: upload, ask, click a citation and land within 1 s; transcript click seeks (AC-6, AC-11)."""
    frontend = ctx.repo_root / "app" / "frontend"
    done = ctx.run("npm run e2e --silent", cwd=frontend, capture_output=True, text=True, shell=True, timeout=1800)
    tail = " | ".join((done.stdout + done.stderr).strip().splitlines()[-3:])[:300]
    return [Check("AC-6", "Playwright: clicking a citation lands the player within 1 s", PASS if done.returncode == 0 else FAIL, tail),
            Check("AC-11", "Playwright: clicking a transcript line seeks the player", PASS if done.returncode == 0 else FAIL, tail)]


# The suite ----------------------------------------------------------------------------------------------------------

SUITE: list[tuple[str, Callable[[Context], list[Check]]]] = [
    ("AC-1", ac1_guard), ("AC-2", ac2_formats), ("AC-2", ac2_library), ("AC-2", ac2_uploads), ("AC-3", ac3_youtube),
    ("AC-4", ac4_ac5), ("AC-6", ac6_timestamps), ("AC-7", ac7_visual), ("AC-7", ac7_validator), ("AC-8", ac8_duplicate),
    ("AC-9", ac9_manual), ("AC-10", ac10_audit), ("AC-11", ac11_voice), ("AC-11", ac11_translation), ("AC-12", ac12_scope),
]


def run_suite(ctx: Context, *, only: set[str] | None = None, with_e2e: bool = False, with_validator: bool = True) -> list[Check]:
    """Run every check. A check that cannot run becomes a ``pending`` row with the reason; an error becomes a ``fail`` row."""
    suite = list(SUITE) + ([("AC-6", e2e)] if with_e2e else [])
    out: list[Check] = []
    for ac, function in suite:
        if only and ac not in only and not (ac == "AC-4" and "AC-5" in only):
            continue
        if function is ac7_validator and not with_validator:
            continue
        ctx.echo(f"{ac}: {function.__name__}")
        try:
            out += function(ctx)
        except _Pending as pending:
            out.append(Check(ac, function.__name__.replace("_", " "), PENDING, str(pending)))
        except ApiDown as down:
            out.append(Check(ac, function.__name__.replace("_", " "), PENDING, str(down)))
        except (ApiError, TimeoutError, OSError, KeyError, AssertionError, subprocess.SubprocessError) as error:
            out.append(Check(ac, function.__name__.replace("_", " "), FAIL, f"{type(error).__name__}: {error}"[:400]))
    return out


def expected_criteria() -> list[str]:
    return [f"AC-{i}" for i in range(1, 13)]


def summarize(checks: list[Check]) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = {ac: {PASS: 0, FAIL: 0, PENDING: 0, MANUAL: 0} for ac in expected_criteria()}
    for check in checks:
        table.setdefault(check.ac, {PASS: 0, FAIL: 0, PENDING: 0, MANUAL: 0})[check.status] += 1
    return table


def verdict(counts: dict[str, int]) -> str:
    if counts[FAIL]:
        return "❌ fail"
    if counts[PENDING]:
        return "⏳ pending assets"
    if counts[MANUAL] and not counts[PASS]:
        return "👤 manual"
    return "✅ pass" + (" (+ manual steps)" if counts[MANUAL] else "")


ICON = {PASS: "✅ pass", FAIL: "❌ fail", PENDING: "⏳ pending", MANUAL: "👤 manual"}


def render_report(checks: list[Check], *, when: datetime | None = None, evidence_file: str | None = None) -> str:
    when = when or datetime.now(UTC)
    table = summarize(checks)
    lines = ["# Acceptance Report", "",
             f"- **Generated:** {when.strftime('%Y-%m-%d %H:%M UTC')} by `wele acceptance run`",
             "- **Criteria:** [ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md) · **Steps:** [QA_VERIFICATION_CHECKLIST.md](QA_VERIFICATION_CHECKLIST.md)",
             "- **Reading it:** ✅ measured and met · ❌ measured and not met (cause given) · ⏳ not measurable yet (an asset, service or flag is "
             "missing) · 👤 a step that stays manual. Nothing here is estimated.", ]
    if evidence_file:
        lines.append(f"- **Raw results:** `{evidence_file}` (in the data root, not committed)")
    lines += ["", "## Summary", "", "| Criterion | ✅ | ❌ | ⏳ | 👤 | Status |", "|---|---|---|---|---|---|"]
    for ac in expected_criteria():
        c = table[ac]
        lines.append(f"| {ac} | {c[PASS]} | {c[FAIL]} | {c[PENDING]} | {c[MANUAL]} | {verdict(c) if sum(c.values()) else '⏳ not run'} |")
    failing = [c for c in checks if c.status == FAIL]
    lines += ["", "## Failing criteria", ""]
    lines += [f"- **{c.ac}** {c.name}: {c.detail}" for c in failing] or ["None of the checks that ran failed."]
    lines += ["", "## Pending real assets", ""]
    pending = [c for c in checks if c.status == PENDING]
    lines += [f"- **{c.ac}** {c.name}: {c.detail}" for c in pending] or ["Nothing is pending."]
    lines += ["", "## All checks", "", "| AC | Check | Result | Detail and evidence |", "|---|---|---|---|"]
    for c in checks:
        detail = c.detail.replace("|", "\\|").replace("\n", " ")
        if c.evidence:
            detail += " — " + ", ".join(c.evidence)
        lines.append(f"| {c.ac} | {c.name.replace('|', '\\|')} | {ICON[c.status]} | {detail} |")
    lines += ["", "## Known pending item", "",
              "- The real Hindi, Tamil and Malayalam clip check was deferred to the end of the project. "
              "The AC-4 rows above stay pending until those clips are in the gold set.", "",
              "## Sign-off", "", "| Area | Result | Date | Notes |", "|---|---|---|---|",
              "| AC-1 … AC-12 | ☐ Pass ☐ Fail | | |", ""]
    return "\n".join(lines)


def save(ctx: Context, checks: list[Check], report: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    evidence = ctx.bakeoff_root / "runs" / f"acceptance-{stamp}.json"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps([asdict(c) for c in checks], indent=2, ensure_ascii=False), encoding="utf-8")
    report.write_text(render_report(checks, evidence_file=f"bakeoff/runs/{evidence.name}"), encoding="utf-8")
    return report
