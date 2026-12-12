"""``wele bakeoff ...`` and ``wele acceptance ...`` (registered in :mod:`wele.cli`)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

bakeoff_app = typer.Typer(help="The language bake-off (I4, WF-07).", no_args_is_help=True)
acceptance_app = typer.Typer(help="The acceptance suite (AC-1 ... AC-12).", no_args_is_help=True)

SCORECARD = Path("docs") / "quality" / "LANGUAGE_SCORECARD.md"
REPORT = Path("docs") / "quality" / "ACCEPTANCE_REPORT.md"


def _setup():  # type: ignore[no-untyped-def]
    from wele.cli import _settings
    from wele.storage.bootstrap import prepare_storage

    settings = _settings()
    resolver = prepare_storage(settings).resolver
    return settings, resolver, resolver.physical("local-storage/bakeoff")


def _repo_root() -> Path:
    from wele.config import find_repo_root

    return find_repo_root()


@bakeoff_app.command("import")
def import_command(source: Optional[Path] = typer.Option(None, "--source", help="A folder laid out like bakeoff/ (gold/, frames/, queries/) to copy in.")) -> None:
    """Check the gold set's layout, hash its files, and freeze the hashes. With --source, copy the set in first."""
    from bakeoff import goldset

    _, _, root = _setup()
    try:
        gold, manifest = goldset.import_gold(root, source)
    except (FileNotFoundError, FileExistsError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None
    if gold.empty:
        typer.echo(f"The gold set in {root} is empty. Layout: gold/<en|hi|ta|ml|mixed>/<clip>.<audio> + <clip>.txt; "
                   "frames/<latin|devanagari|tamil|malayalam>/<frame>.png + .txt; queries/*.json (see app/tools/bakeoff/goldset.py).", err=True)
        raise typer.Exit(1)
    seconds = gold.speech_seconds()
    typer.echo(f"Speech clips: {len(gold.speech)} ({', '.join(f'{k} {v / 60:.1f} min' for k, v in sorted(seconds.items()))})")
    typer.echo(f"Frames: {len(gold.frames)} ({gold.frame_counts()})")
    typer.echo(f"Questions: {len(gold.queries)} ({sum(1 for q in gold.queries if q.question_language != q.video_language)} cross-language)")
    typer.echo(f"Hashed {manifest['file_count']} files; set SHA-256 {manifest['set_sha256'][:16]}…")
    for note in gold.notes:
        typer.echo(f"short: {note}")
    for problem in gold.problems:
        typer.echo(f"PROBLEM: {problem}", err=True)
    raise typer.Exit(1 if gold.problems else 0)


@bakeoff_app.command("export-reference")
def export_command(video_id: str, language: str = typer.Option(..., "--language", help="en, hi, ta, ml or mixed."),
                   name: Optional[str] = typer.Option(None, "--name", help="Clip name (default: the video id).")) -> None:
    """Export a video's corrected transcript (I10) and its audio into the gold set as a reference. Check it against the audio."""
    from bakeoff import goldset
    from wele.storage.artifacts import ArtifactStore

    _, resolver, root = _setup()
    audio = resolver.physical(f"local-storage/audio/{video_id}/speech_16k_mono.wav")
    try:
        info = goldset.export_reference(root, ArtifactStore(resolver), video_id, language, name, audio)
    except (FileExistsError, ValueError, LookupError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None
    typer.echo(f"Wrote {info['reference']} ({info['segments']} segments, {info['corrected_segments']} corrected)")
    if info["warning"]:
        typer.echo(f"WARNING: {info['warning']}", err=True)


@bakeoff_app.command("run")
def run_command(kinds: Optional[list[str]] = typer.Option(None, "--kind", help="Only these kinds: asr, ocr, embed, rerank, qa, lid."),
                candidates: Optional[list[str]] = typer.Option(None, "--candidate", help="Only these candidate ids."),
                live_qa: bool = typer.Option(False, "--live-qa", help="Also measure answers/citations through the running API."),
                scorecard: bool = typer.Option(True, "--scorecard/--no-scorecard", help="Write the scorecard afterwards.")) -> None:
    """Run every candidate that the gold set and the installed models allow; skip the rest with the reason."""
    from bakeoff import goldset, runner
    from bakeoff import scorecard as sc
    from bakeoff.apiclient import ApiClient
    from bakeoff.live import LiveBackends

    settings, resolver, root = _setup()
    gold = goldset.scan(root)
    if gold.empty:
        typer.echo(f"The gold set in {root} is empty, so there is nothing to measure. Build it (WF-07 section 1) and run `wele bakeoff import`.", err=True)
        if scorecard:
            sc.write_scorecard(root, _repo_root() / SCORECARD)
            typer.echo(f"{SCORECARD} is marked pending.")
        raise typer.Exit(1)
    run_id = runner.new_run_id()
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    api = ApiClient.local(settings.api_port) if live_qa else None
    backends = LiveBackends(settings, resolver, run_dir, api)
    try:
        summary = runner.run_bakeoff(root, gold, backends, kinds=set(kinds) if kinds else None,
                                     candidate_ids=set(candidates) if candidates else None, live_qa=live_qa, run_id=run_id, echo=typer.echo)
    finally:
        backends.close()
    typer.echo(f"Run {summary.run_id}: {summary.count('ok')} measured, {summary.count('skipped')} skipped, {summary.count('failed')} failed.")
    if scorecard:
        out, measured = sc.write_scorecard(root, _repo_root() / SCORECARD)
        typer.echo(f"Wrote {out}" + ("" if measured else " (pending: nothing was measured)"))
    raise typer.Exit(0 if summary.count("ok") else 1)


@bakeoff_app.command("scorecard")
def scorecard_command(run: Optional[str] = typer.Option(None, "--run", help="A run id (default: the newest run that measured something).")) -> None:
    """Write docs/quality/LANGUAGE_SCORECARD.md from a run's measured results, or mark it pending when there is none."""
    from bakeoff import scorecard as sc

    _, _, root = _setup()
    run_dir = root / "runs" / run if run else None
    if run_dir is not None and not (run_dir / "run.json").is_file():
        typer.echo(f"No run {run} in {root / 'runs'}", err=True)
        raise typer.Exit(2)
    out, measured = sc.write_scorecard(root, _repo_root() / SCORECARD, run_dir)
    typer.echo(f"Wrote {out}" + ("" if measured else " (pending: no run has measured anything)"))


@acceptance_app.command("run")
def acceptance_run(test_dir: Optional[Path] = typer.Option(None, "--test-dir", help="Test assets (default: WELE_TEST_MEDIA_DIR, else ~/Videos/WeLe-Test)."),
                   only: Optional[list[str]] = typer.Option(None, "--only", help="Only these criteria, e.g. --only AC-4 --only AC-10."),
                   upload: bool = typer.Option(False, "--upload", help="Allow checks that add the test videos and YouTube links to the library."),
                   e2e: bool = typer.Option(False, "--e2e", help="Also run the Playwright flow (AC-6, AC-11)."),
                   report: bool = typer.Option(True, "--report/--no-report", help="Write docs/quality/ACCEPTANCE_REPORT.md.")) -> None:
    """Run AC-1 ... AC-12 against what exists; checks that cannot run are reported as pending with the reason."""
    from bakeoff import acceptance
    from bakeoff.apiclient import ApiClient

    settings, resolver, root = _setup()
    folder = test_dir or settings.test_media_dir or (Path.home() / "Videos" / "WeLe-Test")
    ctx = acceptance.Context(settings, resolver, folder, root, ApiClient.local(settings.api_port), upload, _repo_root(), typer.echo)
    checks = acceptance.run_suite(ctx, only=set(only) if only else None, with_e2e=e2e)
    for check in checks:
        typer.echo(f"{check.status.upper():8} {check.ac:5} {check.name}: {check.detail[:160]}".encode("ascii", "replace").decode())
    if report:
        typer.echo(f"Wrote {acceptance.save(ctx, checks, _repo_root() / REPORT)}")
    raise typer.Exit(1 if any(c.status == acceptance.FAIL for c in checks) else 0)
