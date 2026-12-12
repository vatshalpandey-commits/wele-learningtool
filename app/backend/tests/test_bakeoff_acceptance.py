"""the acceptance suite skips cleanly when an asset or a service is missing, and judges what it can measure."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from bakeoff import acceptance as acc
from bakeoff import goldset, runner
from bakeoff.apiclient import ApiClient, ApiDown
from test_bakeoff_run import FakeBackends, make_gold


class DownApi(ApiClient):
    def __init__(self) -> None:  # no HTTP client at all
        pass

    def reachable(self) -> bool:
        return False

    def call(self, *a: Any, **k: Any) -> Any:
        raise ApiDown("The WeLe API is not reachable")


class FakeApi(ApiClient):
    """Canned answers, shaped like the real API's."""

    def __init__(self, videos: list[dict[str, Any]], answers: dict[str, dict[str, Any]]) -> None:
        self._videos, self._answers = videos, answers
        self.asked: list[tuple[str | None, str, str]] = []

    def reachable(self) -> bool:
        return True

    def health(self) -> dict[str, Any]:
        return {"offline_guard": {"enabled": True, "last_self_test_at": "2026-11-08T00:00:00Z", "blocked_last_24h": 0}}

    def videos(self) -> list[dict[str, Any]]:
        return self._videos

    def json(self, method: str, path: str, expect: tuple[int, ...] = (200,), **kwargs: Any) -> Any:
        return {"items": []}

    def ask(self, video_id: str | None, text: str, *, scope: str = "video", timeout_s: float = 0, **extra: Any) -> dict[str, Any]:
        self.asked.append((video_id, text, scope))
        return self._answers[text.split()[0] if scope == "video" else "library"]


def video(vid: str, language: str, duration: float = 900.0, status: str = "ready") -> dict[str, Any]:
    return {"video_id": vid, "title": vid, "status": status, "duration_s": duration, "primary_language": language}


def cite(vid: str, start: float, end: float, **extra: Any) -> dict[str, Any]:
    return {"video_id": vid, "start": start, "end": end, "video_title": vid, "kind": "record", **extra}


def turn(citations: list[dict[str, Any]], status: str = "completed") -> dict[str, Any]:
    return {"turn_id": "t1", "status": status, "error": None, "intent": "point", "latency_ms": 5,
            "answer": {"sentences": [{"text": "x", "text_en": None, "citations": citations}]}}


@pytest.fixture
def ctx(settings, storage, tmp_path: Path):  # type: ignore[no-untyped-def]
    def no_subprocess(command: Any, **kwargs: Any) -> Any:  # the audit would otherwise run against the developer's real data root
        return subprocess.CompletedProcess(command, 2, "", "Qdrant is not reachable: not running")

    return acc.Context(settings, storage, tmp_path / "WeLe-Test", tmp_path / "bakeoff", DownApi(), False, tmp_path,
                       lambda _m: None, no_subprocess)


def by_name(checks: list[acc.Check]) -> dict[str, acc.Check]:
    return {c.name: c for c in checks}


def test_asset_lookup_by_id_prefix(ctx: acc.Context) -> None:
    assert ctx.asset("V-EN") is None  # the folder does not exist
    ctx.test_dir.mkdir(parents=True)
    (ctx.test_dir / "V-EN lecture.mp4").write_bytes(b"x")
    (ctx.test_dir / "V-ENGLISH.mp4").write_bytes(b"x")
    (ctx.test_dir / "v-hi.mkv").write_bytes(b"x")
    assert ctx.asset("V-EN") == ctx.test_dir / "V-EN lecture.mp4"
    assert ctx.asset("V-HI") == ctx.test_dir / "v-hi.mkv"
    assert ctx.asset("V-TA") is None


def test_everything_that_needs_assets_or_services_is_pending_not_failed(ctx: acc.Context) -> None:
    checks = acc.run_suite(ctx, with_validator=False)
    assert checks and not [c for c in checks if c.status == acc.FAIL], [c for c in checks if c.status == acc.FAIL]
    acs = {c.ac for c in checks}
    assert {f"AC-{i}" for i in range(1, 13)} <= acs  # every criterion appears
    pending = [c for c in checks if c.status == acc.PENDING]
    assert any("not running" in c.detail or "not reachable" in c.detail for c in pending)
    ac4 = [c for c in checks if c.ac == "AC-4"]
    assert ac4 and all(c.status == acc.PENDING and "No bake-off run" in c.detail for c in ac4)


def test_ac1_reads_network_events(ctx: acc.Context, db) -> None:  # type: ignore[no-untyped-def]
    assert acc.ac1_guard(ctx)[0].status == acc.PASS
    db.execute("INSERT INTO network_events (component, destination, action) VALUES ('x', 'example.com:443', 'allowed')")
    db.commit()
    bad = acc.ac1_guard(ctx)[0]
    assert bad.status == acc.FAIL and "1 allowed" in bad.detail
    manual = [c for c in acc.ac1_guard(ctx) if c.status == acc.MANUAL]
    assert manual and "network adapter" in manual[0].name


def test_ac1_health_check_needs_a_self_test(ctx: acc.Context) -> None:
    ctx.api = FakeApi([], {})
    health = [c for c in acc.ac1_guard(ctx) if "GET /health" in c.name][0]
    assert health.status == acc.PASS


def test_ac10_is_pending_when_qdrant_is_down_and_judges_the_audit(ctx: acc.Context) -> None:
    with pytest.raises(acc._Pending, match="Qdrant is not reachable"):
        acc.ac10_audit(ctx)
    ctx.run = lambda command, **kw: subprocess.CompletedProcess(command, 0, "audit: 120 points, all valid", "")
    assert acc.ac10_audit(ctx)[0].status == acc.PASS
    ctx.run = lambda command, **kw: subprocess.CompletedProcess(command, 1, "3 invalid points", "")
    assert acc.ac10_audit(ctx)[0].status == acc.FAIL


def test_ac2_formats(ctx: acc.Context) -> None:
    assert acc.ac2_formats(ctx)[0].status == acc.PASS


def test_uploads_need_the_flag_and_the_assets(ctx: acc.Context) -> None:
    ctx.api = FakeApi([], {})
    with pytest.raises(acc._Pending, match="--upload"):
        acc.ac2_uploads(ctx)
    ctx.upload = True
    with pytest.raises(acc._Pending, match="V-HI, V-BIG, V-NOAUDIO not found"):
        acc.ac2_uploads(ctx)
    with pytest.raises(acc._Pending, match="V-EN, V-COPY"):
        acc.ac8_duplicate(ctx)


def test_ac4_ac5_from_a_measured_run(ctx: acc.Context) -> None:
    make_gold(ctx.bakeoff_root, hi_seconds=700.0)
    runner.run_bakeoff(ctx.bakeoff_root, goldset.scan(ctx.bakeoff_root), FakeBackends(hi_text="यह एक परीक्षण"), run_id="run-a")
    checks = acc.ac4_ac5(ctx)
    named = by_name(checks)
    assert named["`hi` WER ≤ 20%"].status == acc.FAIL and "25.0%" in named["`hi` WER ≤ 20%"].detail
    assert named["`ta` CER ≤ 12%"].status == acc.PENDING and "only 0.5 min scored" in named["`ta` CER ≤ 12%"].detail
    assert named["`en` WER ≤ 10%"].status == acc.PENDING
    five = [c for c in checks if c.name.startswith("Cross-language")][0]
    assert five.status == acc.PENDING and "only 1 cross-language" in five.detail


def test_ac6_checks_the_cited_times(ctx: acc.Context) -> None:
    good = {"What": turn([cite("v1", 595, 605)]), "Summarize": turn([cite("v1", 725, 740), cite("v1", 750, 775)])}
    ctx.api = FakeApi([video("v1", "ta")], good)
    checks = acc.ac6_timestamps(ctx)
    assert [c.status for c in checks if c.status != acc.MANUAL] == [acc.PASS, acc.PASS]
    bad = {"What": turn([cite("v1", 100, 110)]), "Summarize": turn([cite("v1", 600, 650)])}
    ctx.api = FakeApi([video("v1", "ta")], bad)
    failed = acc.ac6_timestamps(ctx)
    assert [c.status for c in failed if c.status != acc.MANUAL] == [acc.FAIL, acc.FAIL]
    assert "1 of 1 citations outside" in failed[1].detail
    ctx.api = FakeApi([video("v1", "ta", duration=300)], good)
    with pytest.raises(acc._Pending, match="longer than 13:00"):
        acc.ac6_timestamps(ctx)


def test_ac12_scope_and_per_video_limit(ctx: acc.Context) -> None:
    answers = {"Summarize": turn([cite("v1", 0, 60, kind="chapter")]),
               "library": turn([cite("v1", 1, 2), cite("v1", 3, 4), cite("v2", 5, 6)])}
    ctx.api = FakeApi([video("v1", "en"), video("v2", "en")], answers)
    assert [c.status for c in acc.ac12_scope(ctx)] == [acc.PASS, acc.PASS]
    answers["library"] = turn([cite("v1", i, i + 1) for i in range(4)])
    assert acc.ac12_scope(ctx)[1].status == acc.FAIL
    answers["Summarize"] = turn([cite("v2", 0, 60, kind="chapter")])
    assert acc.ac12_scope(ctx)[0].status == acc.FAIL  # cited another video


def test_a_crashing_check_is_a_failure_with_its_cause(ctx: acc.Context, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_c: acc.Context) -> list[acc.Check]:
        raise KeyError("answer")

    monkeypatch.setattr(acc, "SUITE", [("AC-12", boom)])
    checks = acc.run_suite(ctx)
    assert checks[0].status == acc.FAIL and "KeyError" in checks[0].detail


def test_report_lists_failures_and_pending_and_every_criterion() -> None:
    checks = [acc.Check("AC-2", "formats", acc.PASS, "ok"), acc.Check("AC-4", "hi WER", acc.FAIL, "25.0% > 20%"),
              acc.Check("AC-3", "youtube", acc.PENDING, "needs --upload"), acc.Check("AC-1", "airplane", acc.MANUAL, "do it")]
    text = acc.render_report(checks, evidence_file="bakeoff/runs/acceptance-x.json")
    assert "| AC-4 | 0 | 1 | 0 | 0 | ❌ fail |" in text
    assert "| AC-3 | 0 | 0 | 1 | 0 | ⏳ pending assets |" in text
    assert "| AC-9 | 0 | 0 | 0 | 0 | ⏳ not run |" in text
    assert "- **AC-4** hi WER: 25.0% > 20%" in text and "- **AC-3** youtube: needs --upload" in text
    assert "deferred by the user" in text and "acceptance-x.json" in text


def test_save_writes_report_and_evidence(ctx: acc.Context, tmp_path: Path) -> None:
    report = acc.save(ctx, [acc.Check("AC-2", "formats", acc.PASS, "ok")], tmp_path / "REPORT.md")
    assert "AC-2" in report.read_text(encoding="utf-8")
    saved = list((ctx.bakeoff_root / "runs").glob("acceptance-*.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text(encoding="utf-8"))[0]["ac"] == "AC-2"


def test_cli_scorecard_and_run_with_an_empty_gold_set(settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from wele.cli import app

    repo = tmp_path / "repo"
    (repo / "docs/quality").mkdir(parents=True)
    monkeypatch.setattr("bakeoff.cli._repo_root", lambda: repo)
    monkeypatch.setenv("WELE_DATA_ROOT", str(settings.data_root))
    monkeypatch.setenv("WELE_ENV_FILE", "")
    result = CliRunner().invoke(app, ["bakeoff", "run"])
    assert result.exit_code == 1 and "gold set" in result.output and "is empty" in result.output
    assert "Pending" in (repo / "docs/quality/LANGUAGE_SCORECARD.md").read_text(encoding="utf-8")
    result = CliRunner().invoke(app, ["bakeoff", "import"])
    assert result.exit_code == 1 and "empty" in result.output
