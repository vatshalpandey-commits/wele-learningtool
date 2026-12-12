"""The built-in stages: probe, playback_proxy, audio_extract (WF-01 section 2) and the YouTube download.

Later prompts register their own stages in the same registry. ``register_builtin`` is called by the worker's
entry point, so importing this module does not change the default registry.

Each stage can say whether its output already exists (``reuse``), so a retry or a re-run does not repeat work.
The first stage of a ``rerun_stage`` job always runs: the user asked for it.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from wele.storage.db import connect
from wele.storage.registration import register_staged_file
from wele.system import find_executable
from wele.video import download as yt
from wele.video import media
from wele.video.youtube import DOWNLOAD_HOSTS
from wele.worker.stages import JobLeaseLost, StageContext, StageError, StageRegistry, StopRequested

log = logging.getLogger("wele.stages")

PLAYBACK = "local-storage/videos/{id}/playback.mp4"
POSTER = "local-storage/videos/{id}/poster.webp"
AUDIO = "local-storage/audio/{id}/speech_16k_mono.wav"
HASH_BLOCK = 8 * 1024 * 1024


def _video(ctx: StageContext) -> sqlite3.Row:
    with closing(connect(ctx.resolver.db_path)) as conn:
        row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (ctx.video_id,)).fetchone()
    if row is None:
        raise StageError("E_INTERNAL", "The video of this job no longer exists", retryable=False)
    return row  # type: ignore[no-any-return]


def _tool(ctx: StageContext, name: str) -> Path:
    configured = ctx.settings.ffprobe_path if name == "ffprobe" else ctx.settings.ffmpeg_path
    found = find_executable(name, configured)
    if found is None:
        raise StageError("E_INTERNAL", f"{name} was not found. Run `wele doctor` for the fix.", retryable=False)
    return found


def _original(ctx: StageContext, video: sqlite3.Row) -> Path:
    """The original file, wherever it is now. An archived original whose folder isn't connected fails the stage (I12)."""
    from wele.storage.originals import ArchiveUnavailableError, original_file

    try:
        return original_file(ctx.resolver, video)
    except ArchiveUnavailableError as error:
        raise StageError("E_ARCHIVE_UNAVAILABLE", str(error), retryable=False) from None


def _fail(error: media.MediaError) -> StageError:
    return StageError(error.code, error.message, retryable=False if error.code != "E_INTERNAL" else None)


def _interrupted(ctx: StageContext) -> bool:
    """True when the worker is stopping or the job was cancelled or taken over: tools poll this to stop early."""
    if ctx.should_stop():
        return True
    try:
        ctx.check_job_lease()
    except JobLeaseLost:
        return True
    return False


def _after_interrupt(ctx: StageContext) -> None:
    """A tool stopped early. Cancel and lost lease raise from the lease check; a plain stop re-queues the job."""
    ctx.check_job_lease()
    raise StopRequested()


def _progress(ctx: StageContext):  # type: ignore[no-untyped-def]
    return lambda fraction: ctx.progress(int(fraction * 1000), 1000)


def _exists(ctx: StageContext, logical: str | None) -> bool:
    if not logical:
        return False
    try:
        return ctx.resolver.physical(logical).is_file()
    except Exception:
        return False


def _place(ctx: StageContext, tmp: Path, logical: str) -> None:
    dest = ctx.resolver.physical(logical)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, dest)


# probe ----------------------------------------------------------------------------------------------------

def probe_reuse(ctx: StageContext) -> str | None:
    info = ctx.artifacts.matching(ctx.video_id or "", "probe", "", None, {})
    row = _video(ctx)
    return info.artifact_id if info and row["playback_strategy"] and row["duration_s"] else None


def probe_stage(ctx: StageContext) -> None:
    video = _video(ctx)
    source = _original(ctx, video)
    if not source.is_file():
        raise StageError("E_PROBE_FAILED", "The original file is missing", retryable=False)
    ffprobe = _tool(ctx, "ffprobe")
    try:
        raw = media.run_ffprobe(ffprobe, source)
        result = media.parse_probe(raw, size_bytes=video["size_bytes"], extension=source.suffix)
    except media.MediaError as error:
        raise _fail(error) from None
    ctx.artifacts.write(video_id=video["video_id"], artifact_type="probe", data=result.data, params={})
    data = result.data
    ctx.update_video(
        duration_s=data["duration_s"], container=data["container"], video_codec=data["video"]["codec"],
        audio_codec=data["audio"]["codec"] if data["audio"] else None, width=data["video"]["width"], height=data["video"]["height"],
        fps=data["video"]["fps"], has_audio=1 if data["audio"] else 0, playback_strategy=data["playback_strategy"],
    )
    ctx.progress(1, 1)
    log.info("Probed %s: %s %s, %.1f s, strategy %s", video["video_id"], data["container"], data["video"]["codec"],
             data["duration_s"], data["playback_strategy"])


# playback_proxy -------------------------------------------------------------------------------------------

def playback_reuse(ctx: StageContext) -> bool:
    video = _video(ctx)
    strategy = video["playback_strategy"]
    if strategy is None or not _exists(ctx, video["poster_path"]):
        return False
    return strategy == "original" or _exists(ctx, video["playback_path"])


def playback_stage(ctx: StageContext) -> None:
    video = _video(ctx)
    strategy = video["playback_strategy"]
    if strategy not in ("original", "remux", "transcode"):
        raise StageError("E_INTERNAL", "The playback strategy is not known: probe has not run", retryable=False)
    video_id = video["video_id"]
    source = _original(ctx, video)
    ffmpeg = _tool(ctx, "ffmpeg")
    duration = float(video["duration_s"])
    columns: dict[str, Any] = {}
    if strategy in ("remux", "transcode"):
        probe = {"duration_s": duration, "video": {"width": video["width"], "height": video["height"]}, "audio": ({"codec": video["audio_codec"]} if video["has_audio"] else None)}
        tmp = ctx.tmp_path(".mp4")
        try:
            used = media.make_playback_copy(ffmpeg, source, tmp, strategy, probe, on_progress=_progress(ctx), should_stop=lambda: _interrupted(ctx))
        except InterruptedError:
            _after_interrupt(ctx)
            return
        except media.MediaError as error:
            raise _fail(error) from None
        _place(ctx, tmp, PLAYBACK.format(id=video_id))
        columns["playback_path"] = PLAYBACK.format(id=video_id)
        log.info("Playback copy of %s made by %s", video_id, used)
    else:
        columns["playback_path"] = None
    poster = ctx.tmp_path(".webp")
    try:
        media.make_poster(ffmpeg, source, poster, duration)
    except media.MediaError as error:
        raise _fail(error) from None
    _place(ctx, poster, POSTER.format(id=video_id))
    columns["poster_path"] = POSTER.format(id=video_id)
    ctx.update_video(**columns)
    ctx.progress(1000, 1000)


# audio_extract --------------------------------------------------------------------------------------------

def audio_reuse(ctx: StageContext) -> bool:
    video = _video(ctx)
    return bool(video["has_audio"]) and _exists(ctx, video["audio_path"])


def audio_stage(ctx: StageContext) -> None:
    video = _video(ctx)
    if not video["has_audio"]:
        ctx.update_video(has_audio=0, audio_path=None)
        ctx.progress(1, 1)
        return
    video_id = video["video_id"]
    source = _original(ctx, video)
    tmp = ctx.tmp_path(".wav")
    try:
        media.extract_audio(_tool(ctx, "ffmpeg"), source, tmp, float(video["duration_s"]), on_progress=_progress(ctx),
                            should_stop=lambda: _interrupted(ctx))
    except InterruptedError:
        _after_interrupt(ctx)
        return
    except media.MediaError as error:
        raise _fail(error) from None
    _place(ctx, tmp, AUDIO.format(id=video_id))
    ctx.update_video(has_audio=1, audio_path=AUDIO.format(id=video_id))
    ctx.progress(1000, 1000)


# download -------------------------------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def download_stage(ctx: StageContext) -> None:
    """The ``youtube_fetch`` job: download with yt-dlp, then hash and register the file like an upload."""
    intake_id = str(ctx.job.get("intake_id") or "")
    with closing(connect(ctx.resolver.db_path)) as conn:
        intake = conn.execute("SELECT * FROM intakes WHERE intake_id = ?", (intake_id,)).fetchone()
    if intake is None or not intake["youtube_id"]:
        raise StageError("E_INTERNAL", "The link of this download no longer exists", retryable=False)
    directory = ctx.resolver.mkdir(f"local-storage/staging/{intake_id}")
    for leftover in directory.iterdir():  # a retry starts clean
        leftover.unlink(missing_ok=True)
    meta_file = directory / "meta.json"
    runner = getattr(ctx.worker, "ytdlp_runner", None)
    if runner is None:
        executable = find_executable("yt-dlp", ctx.settings.ytdlp_path)
        if executable is None:
            raise StageError("E_INTERNAL", "yt-dlp was not found. Run `wele doctor` for the fix.", retryable=False)
        runner = yt.SubprocessRunner(executable)

    def on_line(line: str) -> None:
        fraction = yt.parse_progress(line)
        if fraction is not None:
            ctx.progress(int(fraction * 1000), 1000)

    guard = ctx.worker.guard
    allowance = guard.open_for_job(DOWNLOAD_HOSTS, job_id=ctx.job_id) if guard is not None else contextlib.nullcontext()
    with allowance:
        result = runner.run(yt.build_args(intake["source_url"], directory, meta_file), on_line, lambda: _interrupted(ctx))
    if _interrupted(ctx):
        _cleanup(directory)
        _after_interrupt(ctx)
    if result.returncode != 0:
        code, message = yt.classify_error(result.stderr)
        _cleanup(directory)
        raise StageError(code, message, retryable=code == "E_YT_RUNTIME")
    files = sorted(p for p in directory.glob("download.*") if p.suffix.lower() in (".mp4", ".mkv", ".webm"))
    if not files:
        _cleanup(directory)
        raise StageError("E_YT_RUNTIME", "yt-dlp finished but left no video file", retryable=True)
    file = files[0]
    meta = yt.read_meta(meta_file)
    title = str(meta.get("title") or intake["youtube_id"])
    ctx.emit("stage_progress", "Hashing the download", data={"stage": "download", "items_done": 999, "items_total": 1000, "eta_s": None})
    sha = sha256_of(file)
    registered = register_staged_file(
        ctx.resolver, intake_id=intake_id, sha256=sha, size_bytes=file.stat().st_size, filename=f"{_safe_name(title)}{file.suffix.lower()}",
        source_type="youtube", staging_file=file, title=title, source_url=intake["source_url"], youtube_id=intake["youtube_id"])
    log.info("Downloaded %s: %s (%s)", intake["youtube_id"], registered.video_id, "duplicate" if registered.duplicate_of else "registered")
    ctx.progress(1000, 1000)


def _safe_name(title: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title).strip(" .")[:120] or "video"


def _cleanup(directory: Path) -> None:
    for item in directory.iterdir():
        item.unlink(missing_ok=True)


# Registration ---------------------------------------------------------------------------------------------

def register_builtin(registry: StageRegistry) -> None:
    registry.register("probe", probe_stage, gpu=False, reuse=probe_reuse)
    registry.register("playback_proxy", playback_stage, gpu=False, reuse=playback_reuse)
    registry.register("audio_extract", audio_stage, gpu=False, reuse=audio_reuse)
    registry.register("download", download_stage, gpu=False)
