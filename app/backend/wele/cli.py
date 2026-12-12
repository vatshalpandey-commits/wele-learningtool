"""The ``wele`` command line: doctor, migrate, contracts, audit, index rebuild, library recover, setup models, backup, diagnostics."""

import json
import os
import time
from pathlib import Path
from typing import Optional

import typer

from wele.bootstrap import load_settings_or_exit

app = typer.Typer(name="wele", help="WeLe command line.", no_args_is_help=True, add_completion=False,
                  pretty_exceptions_enable=False)
contracts_app = typer.Typer(help="Contract types generated from the JSON Schemas (I6).", no_args_is_help=True)
setup_app = typer.Typer(help="One-time setup.", no_args_is_help=True)
app.add_typer(contracts_app, name="contracts")
index_app = typer.Typer(help="The vector index (I5).", no_args_is_help=True)
library_app = typer.Typer(help="Library maintenance (I5).", no_args_is_help=True)
app.add_typer(setup_app, name="setup")
app.add_typer(index_app, name="index")
app.add_typer(library_app, name="library")
backup_app = typer.Typer(help="Backups (I22). Run them from Settings -> Backups; restore here, with WeLe stopped.", no_args_is_help=True)
app.add_typer(backup_app, name="backup")
auth_app = typer.Typer(help="The session token that signs browsers and tools in (ADR-0017).", no_args_is_help=True)
app.add_typer(auth_app, name="auth")
firewall_app = typer.Typer(help="Windows Firewall rules that keep WeLe offline (ADR-0023). WeLe writes them; you run them.", no_args_is_help=True)
app.add_typer(firewall_app, name="firewall")


def _settings():  # type: ignore[no-untyped-def]
    """Validated settings, with the offline guard's environment set before anything imports an ML library."""
    from wele.offline_guard import start_guard

    settings = load_settings_or_exit()
    start_guard(settings)
    return settings


@app.command()
def doctor(as_json: bool = typer.Option(False, "--json", help="Print the results as JSON.")) -> None:
    """Check the toolchain, the services and the data folder. Every failed check prints its fix."""
    from wele.doctor import render, run_checks, run_model_checks

    settings = _settings()
    results = run_checks(settings)
    models = run_model_checks(settings, results)
    if as_json:
        typer.echo(json.dumps({"checks": [r.as_dict() for r in results], "models": [r.as_dict() for r in models]}, indent=2))
    else:
        typer.echo(render(results, models))
    raise typer.Exit(1 if any(r.status == "fail" for r in results + models) else 0)


@app.command("open")
def open_command(print_only: bool = typer.Option(False, "--print", help="Print the sign-in link instead of opening it.")) -> None:
    """Open WeLe in the browser and sign that browser in. The link works once and for one minute."""
    import webbrowser

    from wele import auth

    settings = _settings()
    token = auth.read_token(auth.token_path(settings))
    url = auth.browser_url(settings.api_port, token)
    if url == auth.plain_url(settings.api_port):
        typer.echo("WeLe did not hand out a sign-in link. Is it running? Start it from the tray icon (wele-launcher).", err=True)
        raise typer.Exit(1)
    if print_only:
        typer.echo(url)
    else:
        webbrowser.open(url)
        typer.echo(f"Opened WeLe on http://localhost:{settings.api_port}")


@auth_app.command("reset")
def auth_reset() -> None:
    """Make a new session token. Every browser and tool is signed out after WeLe restarts."""
    from wele import auth

    path = auth.token_path(_settings())
    auth.reset_token(path)
    typer.echo(f"A new session token was written to {path}.")
    typer.echo("Restart WeLe (tray icon -> Restart), then open it from the tray icon to sign your browser in again.")


@app.command()
def migrate() -> None:
    """Create the data folders and apply the pending SQLite migrations."""
    from wele.storage.bootstrap import prepare_storage

    report = prepare_storage(_settings())
    typer.echo(f"Data root: {report.resolver.data_root}")
    typer.echo(f"Folders created: {len(report.folders_created)}")
    names = ", ".join(m.name for m in report.migrations_applied)
    typer.echo(f"Applied: {names}" if names else "No pending migrations")
    typer.echo(f"Schema version: {report.schema_version}")


@contracts_app.command("generate")
def contracts_generate() -> None:
    """Regenerate wele/contracts/_generated/ (Pydantic) and app/frontend/src/contracts/_generated/ (TypeScript)."""
    from wele.contracts import codegen, tsgen

    for name in codegen.generate():
        typer.echo(f"wrote {name}")
    for name in tsgen.generate():
        typer.echo(f"wrote frontend/{name}")


@contracts_app.command("check")
def contracts_check() -> None:
    """Fail if the generated Python or TypeScript types differ from the JSON Schemas."""
    from wele.contracts import codegen, tsgen

    report = codegen.check()
    differences = [*report.differences, *tsgen.check()]  # the Pydantic models and the frontend's TypeScript types
    if not differences:
        typer.echo("Contract types are up to date (Python and TypeScript).")
        return
    for line in differences:
        typer.echo(line, err=True)
    raise typer.Exit(1)


def _qdrant(settings):  # type: ignore[no-untyped-def]
    from wele.offline_guard import current_guard
    from wele.vectordb.qdrant import QdrantClient

    guard = current_guard()
    return QdrantClient(guard.http_client("qdrant", timeout=120.0), settings.qdrant_url, timeout_s=120.0)


def _resolver(settings):  # type: ignore[no-untyped-def]
    from wele.storage.bootstrap import prepare_storage

    return prepare_storage(settings).resolver


@app.command()
def audit() -> None:
    """Audit every point of the vector index against the vector record schema and the counts (AC-10)."""
    from wele.vectordb import qdrant as q
    from wele.vectordb.audit import run_audit

    settings = _settings()
    resolver = _resolver(settings)
    client = _qdrant(settings)
    try:
        target = q.aliases_target(client)
        if target is None:
            typer.echo(f"There is no index yet (no alias {q.ALIAS}). Nothing was audited.", err=True)
            raise typer.Exit(2)
        report = run_audit(client.scroll(q.ALIAS, with_vector=True), resolver, target)
    except q.QdrantUnavailable as error:
        typer.echo(f"Qdrant is not reachable: {error}. Start qdrant.exe (runbook section 7).", err=True)
        raise typer.Exit(2) from None
    finally:
        client.close()
    for line in report.lines():
        typer.echo(line)
    raise typer.Exit(0 if report.passed else 1)


@index_app.command("rebuild")
def index_rebuild() -> None:
    """Rebuild the vector index into a new collection version from the records artifacts, then swap the alias (I5)."""
    from wele.asr.engines import ModelMissing, gpu_device, resolve_local
    from wele.embedding.bge_m3 import EMBED_KEY, BgeM3
    from wele.vectordb import qdrant as q
    from wele.vectordb.rebuild import GpuEmbedder, RebuildFailed, rebuild_index

    settings = _settings()
    resolver = _resolver(settings)
    try:
        model = resolve_local(EMBED_KEY, settings)
    except ModelMissing as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None
    import torch  # noqa: F401  (CUDA libraries before any model)

    embedder = GpuEmbedder(settings, resolver, lambda: BgeM3(model.path, model.ref, device=gpu_device()))
    client = _qdrant(settings)
    try:
        report = rebuild_index(settings, resolver, client, embedder, model.ref, echo=typer.echo)
    except q.QdrantUnavailable as error:
        typer.echo(f"Qdrant is not reachable: {error}", err=True)
        raise typer.Exit(2) from None
    except RebuildFailed as error:
        typer.echo(f"Rebuild failed, the alias was not moved: {error}", err=True)
        raise typer.Exit(1) from None
    finally:
        client.close()
    typer.echo(f"Rebuilt {report.videos} videos into {report.new_collection}: {report.points} points, audit passed, "
               f"smoke queries {report.smoke_hits}; {report.caught_up} caught up during the rebuild.")
    if report.old_collection:
        typer.echo(f"{report.old_collection} is retired (deleted after 7 days).")
    for name in report.deleted_retired:
        typer.echo(f"Deleted the retired collection {name}.")


@library_app.command("recover")
def library_recover(yes: bool = typer.Option(False, "--yes", help="Do not ask before replacing the database.")) -> None:
    """Rebuild the SQLite database from the manifests and artifacts on disk (I5). The old database is kept as a backup."""
    from wele.storage.paths import PathResolver
    from wele.storage.recover import recover_library
    from wele.vectordb import qdrant as q

    settings = _settings()
    resolver = PathResolver.from_settings(settings)
    if not yes and resolver.db_path.exists():
        typer.confirm(f"Replace {resolver.db_path} with one rebuilt from the artifacts (the old one is kept as a backup)?", abort=True)
    client = _qdrant(settings)

    def counts(video_id: str) -> int | None:
        try:
            if q.aliases_target(client) is None:
                return 0
            return client.count(q.ALIAS, q.video_filter(video_id))
        except q.QdrantUnavailable:
            return None

    try:
        report = recover_library(settings, resolver, qdrant_counts=counts, echo=typer.echo)
    finally:
        client.close()
    ready = sum(1 for _, status in report.videos if status == "ready")
    typer.echo(f"Recovered {len(report.videos)} videos ({ready} ready, {len(report.videos) - ready} queued) and "
               f"{report.artifacts} artifacts.")
    for problem in report.skipped:
        typer.echo(f"SKIPPED: {problem}", err=True)


@setup_app.command("models")
def setup_models_command(
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be downloaded; download nothing."),
    include_optional: bool = typer.Option(False, "--include-optional", help="Also pull the optional deep-mode model."),
    only: Optional[list[str]] = typer.Option(None, "--only", help="Only this model key (repeat for several)."),
) -> None:
    """Download every registered model that is not in the local cache (needs the internet).

    Set HF_TOKEN to a Hugging Face read token in this terminal for the gated IndicConformer model; it is used
    for this run only and never stored or logged. Safe to run again."""
    from wele.setup_models import format_bytes, run_setup

    # Windows without Developer Mode cannot create symlinks; the library then copies files and warns on every
    # download. The cache works the same, so keep the output readable.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    from wele.operations.firewall import GROUP, rules_present

    if rules_present():  # ADR-0023: the optional offline rules would stop the downloads
        typer.echo(f"Note: the Windows Firewall group '{GROUP}' is on. If a download fails, run "
                   f"`Disable-NetFirewallRule -Group '{GROUP}'` as administrator, then enable it again afterwards.")
    last: dict[str, float] = {}

    def progress(event) -> None:  # type: ignore[no-untyped-def]
        if event.phase == "downloading" and time.monotonic() - last.get(event.model_key, 0.0) >= 5.0:
            last[event.model_key] = time.monotonic()
            typer.echo(f"  {event.model_key}: {format_bytes(event.done_bytes)} / {format_bytes(event.total_bytes)} {event.message}")

    report = run_setup(_settings(), token=token, include_optional=include_optional, only=only or None,
                       dry_run=dry_run, progress=progress)
    tags = {"present": "[ OK ]", "downloaded": "[ OK ]", "would_download": "[TODO]", "skipped": "[SKIP]", "failed": "[FAIL]"}
    for r in report.results:
        size = format_bytes(r.size_bytes) if r.size_bytes else ""
        revision = f" rev {r.revision[:12]}" if r.revision else ""
        typer.echo(f"{tags[r.status]} {r.model_key:<28} {r.status.replace('_', ' '):<15} {size}{revision}  {r.message}".rstrip())
        if r.fix and r.status == "failed":
            typer.echo(f"       fix: {r.fix}")
    for problem, fix in report.preflight_problems:
        typer.echo(f"PROBLEM: {problem}", err=True)
        if fix:
            typer.echo(f"  fix: {fix}", err=True)
    raise typer.Exit(0 if report.ok else 1)


def _backup_folder(folder: Optional[str], settings) -> str:  # type: ignore[no-untyped-def]
    if folder:
        return folder
    from wele.storage import app_settings
    from wele.storage.paths import PathResolver

    value = app_settings.read_value_if_available(PathResolver.from_settings(settings).db_path, "backup_folder")
    if not value:
        typer.echo("No backup folder is set in this data root. Pass it with --folder, for example --folder E:\\WeLe-backups.", err=True)
        raise typer.Exit(2)
    return str(value)


@backup_app.command("list")
def backup_list(folder: Optional[str] = typer.Option(None, "--folder", help="The backup folder (default: the one in Settings).")) -> None:
    """List the backup sets in the backup folder, oldest first."""
    from wele.operations.backup import BackupStore

    store = BackupStore(_backup_folder(folder, _settings()))
    names = store.set_names()
    if not names:
        typer.echo(f"No backup sets in {store.root}.")
        raise typer.Exit(1)
    snapshot = store.snapshot_info()
    for name in names:
        manifest = store.manifest(name)
        size = sum(int(e["size"]) for e in manifest["files"].values())
        tag = "  (+ Qdrant snapshot)" if snapshot and snapshot.get("set_name") == name else ""
        typer.echo(f"{name}  {len(manifest['files'])} files, {size / 1e6:.1f} MB{tag}")


@backup_app.command("restore")
def backup_restore(
    set_name: str = typer.Option(..., "--set", help="The set to restore: its UTC timestamp, such as 20261109T020000Z (see `wele backup list`)."),
    folder: Optional[str] = typer.Option(None, "--folder", help="The backup folder (default: the one in Settings)."),
    rebuild: bool = typer.Option(False, "--rebuild", help="Rebuild the index instead of restoring the Qdrant snapshot."),
    yes: bool = typer.Option(False, "--yes", help="Do not ask before replacing the database, artifacts and frames."),
) -> None:
    """Restore a backup set into the data root (SQLite, artifacts, frames, posters), then restore the Qdrant
    snapshot or rebuild the index. Refuses to run while WeLe is running."""
    from wele.errors import WeleError
    from wele.operations import restore
    from wele.vectordb import qdrant as q

    settings = _settings()
    running = restore.running_parts(settings.api_port)
    if running:
        typer.echo("WeLe is running. Stop it first (tray menu -> Stop WeLe, or Ctrl+C in the API and worker windows):", err=True)
        for part in running:
            typer.echo(f"  - {part}", err=True)
        raise typer.Exit(3)
    source = _backup_folder(folder, settings)
    resolver = _resolver(settings)
    if not yes:
        typer.confirm(f"Replace the database, artifacts and frames in {resolver.data_root} with backup set {set_name}? "
                      "(The current database is kept next to it.)", abort=True)
    try:
        report = restore.restore_files(resolver, source, set_name, echo=typer.echo)
    except WeleError as error:
        typer.echo(error.message, err=True)
        raise typer.Exit(1) from None
    _resolver(settings)  # apply any migration the restored database still needs
    typer.echo(f"Restored {report.files} files ({report.bytes / 1e6:.1f} MB) from {set_name}.")
    client = _qdrant(settings)
    try:
        restored = False if rebuild else restore.restore_snapshot(client, source, report, echo=typer.echo)
    except q.QdrantUnavailable:
        typer.echo("Qdrant is not running, so the index was not restored. Start qdrant.exe, then run `wele index rebuild`.", err=True)
        raise typer.Exit(4) from None
    finally:
        client.close()
    if restored:
        typer.echo(f"Restored the Qdrant collection {report.collection} from the snapshot and pointed the alias at it.")
        return
    for note in report.notes:
        typer.echo(note)
    missing = restore.missing_media(resolver)
    if missing:
        typer.echo(f"The index was not rebuilt: {len(missing)} media file(s) the restored library uses are not on this PC "
                   "(backups never include videos). Copy your originals back to these paths, then run `wele index rebuild`:", err=True)
        for _video_id, logical in missing[:20]:
            typer.echo(f"  - {resolver.physical(logical)}", err=True)
        raise typer.Exit(5)
    typer.echo("Rebuilding the index from the restored artifacts ...")
    index_rebuild()


@app.command()
def diagnostics() -> None:
    """Build a diagnostics bundle that is safe to share (I23): logs, checks, versions and telemetry, but no media,
    transcripts, questions, answers, titles or tokens."""
    from wele.operations.diagnostics import KEEP_DAYS, build_bundle

    settings = _settings()
    result = build_bundle(settings, _resolver(settings))
    typer.echo(f"Diagnostics bundle: {result.path} ({result.size_bytes / 1e3:.0f} kB). It is deleted after {KEEP_DAYS} days.")


def _register_tools() -> None:
    """``wele bakeoff`` and ``wele acceptance`` live in app/tools/bakeoff. They exist when the repo is present."""
    import sys
    from pathlib import Path

    tools = Path(__file__).resolve().parents[2] / "tools"
    if not (tools / "bakeoff" / "cli.py").is_file():
        return
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    from bakeoff.cli import acceptance_app, bakeoff_app

    app.add_typer(bakeoff_app, name="bakeoff")
    app.add_typer(acceptance_app, name="acceptance")


_register_tools()

@firewall_app.command("show")
def firewall_show(include_python: bool = typer.Option(False, "--include-python", help="Also block Python: every Python program on this PC.")) -> None:
    """Print the rules for this PC and whether they are in place. Changes nothing."""
    from wele.operations import firewall

    found = firewall.programs(_settings(), include_python=include_python)
    typer.echo(firewall.script(found), nl=False)
    count = firewall.rules_present()
    typer.echo("")
    typer.echo(f"# In place now: {'unknown' if count is None else count} enabled rule(s) in the group '{firewall.GROUP}'.")


@firewall_app.command("script")
def firewall_script(out: Path = typer.Option(Path("wele-firewall.ps1"), "--out", help="Where to write the PowerShell file."),
                    include_python: bool = typer.Option(False, "--include-python", help="Also block Python: every Python program on this PC.")) -> None:
    """Write the rules as a PowerShell file to run as administrator. WeLe never runs it."""
    from wele.operations import firewall

    found = firewall.programs(_settings(), include_python=include_python)
    out.write_text(firewall.script(found), encoding="utf-8")
    typer.echo(f"Wrote {out} ({len(found)} rule(s)). Run it in PowerShell as administrator. Undo: Remove-NetFirewallRule -Group '{firewall.GROUP}'")


def main() -> None:
    app()


if __name__ == "__main__":
    main()

