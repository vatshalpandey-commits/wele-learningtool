"""probe, playback_proxy, audio_extract and the YouTube download stage, against media made by FFmpeg test sources.

Tests that need FFmpeg skip cleanly when it is not installed."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import wave
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from wele.config import Settings, load_settings
from wele.storage.db import connect
from wele.storage.intakes import IntakeService
from wele.storage.paths import PathResolver
from wele.video import download as yt
from wele.video import media
from wele.worker.builtin import register_builtin
from wele.worker.runner import Worker
from wele.worker.stages import StageRegistry


def _find(name: str) -> Path | None:
    found = shutil.which(name)
    if found:
        return Path(found)
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    for match in base.glob(f"*FFmpeg*/**/bin/{name}.exe") if base.is_dir() else []:
        return match
    return None


FFMPEG, FFPROBE = _find("ffmpeg"), _find("ffprobe")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None or FFPROBE is None, reason="FFmpeg is not installed")


def make_sample(path: Path, *, video: str, audio: str | None, seconds: int = 2, size: str = "320x240") -> Path:
    assert FFMPEG is not None
    cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size={size}:rate=15"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}"]
    cmd += ["-c:v", video, "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", audio]
    cmd.append(str(path))
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        pytest.skip(f"this FFmpeg cannot make {path.name}: {done.stderr.strip()[-120:]}")
    return path


@pytest.fixture(scope="session")
def samples(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    if FFMPEG is None:
        pytest.skip("FFmpeg is not installed")
    folder = tmp_path_factory.mktemp("samples")
    made: dict[str, Path] = {}
    specs = {
        "h264.mp4": ("libx264", "aac"), "hevc.mkv": ("libx265", "aac"), "vp9.webm": ("libvpx-vp9", "libopus"),
        "silent.mp4": ("libx264", None), "h264.mkv": ("libx264", "aac"),
    }
    for name, (video, audio) in specs.items():
        made[name] = make_sample(folder / name, video=video, audio=audio)
    return made


@pytest.fixture
def registry() -> StageRegistry:
    registry = StageRegistry()
    register_builtin(registry)
    return registry


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=30, worker_poll_interval_s=0.05,
                         ffmpeg_path=FFMPEG, ffprobe_path=FFPROBE, dev_allow_missing_stages=True)


@pytest.fixture
def worker(settings: Settings, storage: PathResolver, registry: StageRegistry) -> Worker:
    return Worker(settings, storage, registry=registry, worker_id="worker-test", sampler=None)


@pytest.fixture
def add_video(storage: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str]) -> Callable[[Path], tuple[str, str]]:
    def add(sample: Path) -> tuple[str, str]:
        video_id = make_video()
        logical = f"local-storage/videos/{video_id}/source{sample.suffix}"
        dest = storage.physical(logical)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(sample, dest)
        with closing(connect(storage.db_path)) as conn:
            conn.execute("UPDATE videos SET original_path = ?, size_bytes = ? WHERE video_id = ?", (logical, dest.stat().st_size, video_id))
        return video_id, make_job("ingest", video_id)

    return add


def video_row(storage: PathResolver, video_id: str) -> sqlite3.Row:
    with closing(connect(storage.db_path)) as conn:
        return conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()  # type: ignore[no-any-return]


def stage_status(storage: PathResolver, job_id: str) -> dict[str, str]:
    with closing(connect(storage.db_path)) as conn:
        return {r["stage"]: r["status"] for r in conn.execute("SELECT stage, status FROM job_stages WHERE job_id = ?", (job_id,))}


# Pure rules -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("ext", "video", "audio", "strategy"), [
    ("mp4", "h264", "aac", "original"), ("m4v", "h264", "aac", "original"), ("webm", "vp9", "opus", "original"),
    ("mp4", "av1", "opus", "original"), ("mp4", "h264", None, "original"),
    ("mkv", "h264", "aac", "remux"), ("mov", "h264", "aac", "remux"), ("mkv", "vp9", "opus", "remux"),
    ("mkv", "hevc", "aac", "transcode"), ("mp4", "hevc", "aac", "transcode"), ("avi", "mpeg4", "mp3", "transcode"),
    ("mp4", "h264", "mp3", "transcode"), ("wmv", "wmv3", "wmav2", "transcode"), ("mp4", "mpeg2video", "aac", "transcode"),
])
def test_playback_strategy_rules(ext: str, video: str, audio: str | None, strategy: str) -> None:
    assert media.choose_strategy(ext, video, audio) == strategy


def raw_probe(**changes: object) -> dict[str, object]:
    raw: dict[str, object] = {
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "12.5"},
        "streams": [{"index": 0, "codec_type": "video", "codec_name": "h264", "width": 1280, "height": 720, "avg_frame_rate": "30000/1001"},
                    {"index": 1, "codec_type": "audio", "codec_name": "aac", "channels": 2, "sample_rate": "48000"}],
    }
    raw.update(changes)
    return raw


def test_parse_probe_builds_the_artifact_data() -> None:
    result = media.parse_probe(raw_probe(), size_bytes=1000, extension=".mp4")
    assert result.data == {
        "duration_s": 12.5, "container": "mp4", "size_bytes": 1000,
        "video": {"codec": "h264", "width": 1280, "height": 720, "fps": 29.97},
        "audio": {"codec": "aac", "channels": 2, "sample_rate": 48000}, "playback_strategy": "original",
    }
    assert result.has_audio and result.audio_stream_index == 1


def test_parse_probe_errors() -> None:
    with pytest.raises(media.MediaError) as no_video:
        media.parse_probe(raw_probe(streams=[{"index": 0, "codec_type": "audio", "codec_name": "aac"}]), size_bytes=1, extension=".mp4")
    assert no_video.value.code == "E_NO_VIDEO_STREAM"
    with pytest.raises(media.MediaError) as no_duration:
        media.parse_probe(raw_probe(format={"format_name": "matroska,webm"}), size_bytes=1, extension=".mkv")
    assert no_duration.value.code == "E_PROBE_FAILED"
    cover = {"index": 0, "codec_type": "video", "codec_name": "mjpeg", "width": 100, "height": 100, "disposition": {"attached_pic": 1}}
    with pytest.raises(media.MediaError):  # a cover picture is not a video
        media.parse_probe(raw_probe(streams=[cover]), size_bytes=1, extension=".mp3")


def test_containers_are_named_by_extension_family() -> None:
    assert media.container_name("matroska,webm", ".mkv") == "matroska" and media.container_name("matroska,webm", ".webm") == "webm"
    assert media.container_name("mov,mp4,m4a,3gp,3g2,mj2", ".mov") == "mov" and media.container_name("avi", ".avi") == "avi"


def test_transcode_arguments_cap_the_height_and_keep_even_sizes() -> None:
    big = media.transcode_args(Path("in.mkv"), width=3840, height=2160, has_audio=True)
    assert "scale=-2:1080" in big and "-cq" in big and big[big.index("-cq") + 1] == "23" and "128k" in big and "+faststart" in big
    odd = media.transcode_args(Path("in.mkv"), width=641, height=481, has_audio=False)
    assert "scale=trunc(iw/2)*2:trunc(ih/2)*2" in odd and "-c:a" not in odd


# Real FFmpeg ----------------------------------------------------------------------------------------------

@needs_ffmpeg
@pytest.mark.parametrize(("name", "container", "codec", "audio", "strategy"), [
    ("h264.mp4", "mp4", "h264", "aac", "original"), ("hevc.mkv", "matroska", "hevc", "aac", "transcode"),
    ("vp9.webm", "webm", "vp9", "opus", "original"), ("silent.mp4", "mp4", None, None, "original"),
    ("h264.mkv", "matroska", "h264", "aac", "remux"),
])
def test_probe_of_generated_files(samples: dict[str, Path], name: str, container: str, codec: str | None, audio: str | None, strategy: str) -> None:
    assert FFPROBE is not None
    path = samples[name]
    result = media.parse_probe(media.run_ffprobe(FFPROBE, path), size_bytes=path.stat().st_size, extension=path.suffix)
    assert result.data["container"] == container and result.data["playback_strategy"] == strategy
    assert (result.data["audio"] or {}).get("codec") == audio
    if codec:
        assert result.data["video"]["codec"] == codec
    assert result.data["video"]["width"] == 320 and result.data["video"]["height"] == 240
    assert 1.5 < result.duration_s < 3


@needs_ffmpeg
def test_probe_of_garbage_fails_cleanly(tmp_path: Path) -> None:
    assert FFPROBE is not None
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"this is not a video" * 100)
    with pytest.raises(media.MediaError) as error:
        media.run_ffprobe(FFPROBE, bad)
    assert error.value.code == "E_PROBE_FAILED"


@needs_ffmpeg
@pytest.mark.parametrize("name", ["h264.mp4", "hevc.mkv", "vp9.webm", "silent.mp4", "h264.mkv"])
def test_the_extracting_stages_produce_playback_poster_and_audio(
    name: str, samples: dict[str, Path], worker: Worker, storage: PathResolver, add_video: Callable[[Path], tuple[str, str]],
) -> None:
    video_id, job_id = add_video(samples[name])
    assert worker.poll_once() is True
    video = video_row(storage, video_id)
    strategy = video["playback_strategy"]
    assert strategy == {"h264.mp4": "original", "hevc.mkv": "transcode", "vp9.webm": "original", "silent.mp4": "original", "h264.mkv": "remux"}[name]
    assert video["duration_s"] and 1.5 < video["duration_s"] < 3 and video["width"] == 320 and video["fps"] == 15

    stages = stage_status(storage, job_id)
    assert stages["probe"] == stages["playback_proxy"] == stages["audio_extract"] == "succeeded"
    assert stages["frame_candidates"] == "skipped"  # not built yet: dev flag skips

    poster = storage.physical(video["poster_path"])
    assert poster.read_bytes()[:4] == b"RIFF" and poster.read_bytes()[8:12] == b"WEBP"
    if strategy == "original":
        assert video["playback_path"] is None
    else:
        playback = storage.physical(video["playback_path"])
        probed = media.parse_probe(media.run_ffprobe(FFPROBE, playback), size_bytes=playback.stat().st_size, extension=".mp4")  # type: ignore[arg-type]
        assert probed.data["video"]["codec"] == "h264" and probed.data["container"] == "mp4"
        assert (probed.data["audio"] or {}).get("codec") in ("aac", None)
        assert playback.read_bytes().find(b"moov") < playback.read_bytes().find(b"mdat")  # faststart

    if name == "silent.mp4":
        assert video["has_audio"] == 0 and video["audio_path"] is None
    else:
        assert video["has_audio"] == 1
        with wave.open(str(storage.physical(video["audio_path"]))) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
            assert 1.5 < wav.getnframes() / 16000 < 3
    assert video["status"] == "indexing" or video["status"] in ("extracting", "transcribing", "analyzing_frames", "indexing")
    with closing(connect(storage.db_path)) as conn:
        probe = conn.execute("SELECT is_current FROM stage_artifacts WHERE video_id = ? AND artifact_type = 'probe'", (video_id,)).fetchall()
    assert [r["is_current"] for r in probe] == [1]
    assert not any(storage.tmp_dir.iterdir())  # nothing left in tmp/


@needs_ffmpeg
def test_a_rerun_reuses_finished_stages_but_runs_the_one_asked_for(
    samples: dict[str, Path], worker: Worker, storage: PathResolver, add_video: Callable[[Path], tuple[str, str]], make_job: Callable[..., str],
) -> None:
    video_id, _ = add_video(samples["h264.mkv"])
    worker.poll_once()
    first = storage.physical(video_row(storage, video_id)["playback_path"]).stat().st_mtime_ns

    second = make_job("rerun_stage", video_id, from_stage="probe")
    worker.poll_once()
    assert stage_status(storage, second)["probe"] == "succeeded"  # asked for: runs
    assert stage_status(storage, second)["playback_proxy"] == "skipped"  # output exists: reused
    assert stage_status(storage, second)["audio_extract"] == "skipped"
    assert storage.physical(video_row(storage, video_id)["playback_path"]).stat().st_mtime_ns == first
    with closing(connect(storage.db_path)) as conn:
        flags = [r["is_current"] for r in conn.execute("SELECT is_current FROM stage_artifacts WHERE video_id = ? AND artifact_type = 'probe' ORDER BY created_at", (video_id,))]
    assert flags == [0, 1]  # the new probe superseded the old one

    third = make_job("rerun_stage", video_id, from_stage="playback_proxy")
    worker.poll_once()
    assert stage_status(storage, third)["playback_proxy"] == "succeeded"
    assert storage.physical(video_row(storage, video_id)["playback_path"]).stat().st_mtime_ns != first


@needs_ffmpeg
def test_an_unreadable_file_fails_the_job_with_a_plain_code(
    worker: Worker, storage: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    video_id = make_video()
    logical = f"local-storage/videos/{video_id}/source.mp4"
    dest = storage.physical(logical)
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"not a video" * 50)
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE videos SET original_path = ? WHERE video_id = ?", (logical, video_id))
    job_id = make_job("ingest", video_id)
    worker.poll_once()
    video = video_row(storage, video_id)
    assert video["status"] == "failed" and video["last_error_code"] == "E_PROBE_FAILED"
    with closing(connect(storage.db_path)) as conn:
        assert conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()["status"] == "failed"


@needs_ffmpeg
def test_cancelling_during_a_transcode_stops_ffmpeg_and_discards_the_output(
    tmp_path: Path, worker: Worker, storage: PathResolver, add_video: Callable[[Path], tuple[str, str]],
) -> None:
    from wele import jobs as job_states
    from wele.storage.db import transaction

    big = make_sample(tmp_path / "long.mkv", video="libx265", audio="aac", seconds=60, size="1280x720")
    video_id, job_id = add_video(big)
    original_progress = worker.record_progress
    cancelled = {"done": False}

    def cancel_when_transcoding(ctx, done, total):  # type: ignore[no-untyped-def]
        original_progress(ctx, done, total)
        if ctx.stage == "playback_proxy" and not cancelled["done"]:
            cancelled["done"] = True
            with closing(connect(storage.db_path)) as conn, transaction(conn):
                job_states.cancel_job(conn, ctx.job_id)

    worker.record_progress = cancel_when_transcoding  # type: ignore[method-assign]
    worker.poll_once()
    with closing(connect(storage.db_path)) as conn:
        assert conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()["status"] == "cancelled"
    assert video_row(storage, video_id)["playback_path"] is None
    assert not storage.physical(f"local-storage/videos/{video_id}/playback.mp4").exists()
    assert not any(storage.tmp_dir.iterdir())


# YouTube download -----------------------------------------------------------------------------------------

class FakeYtDlp:
    """Stands in for yt-dlp: writes ``download.mp4`` and ``meta.json`` where the arguments say."""

    def __init__(self, source: Path | None, *, returncode: int = 0, stderr: str = "", title: str = "A Lecture: Part 1/2") -> None:
        self.source, self.returncode, self.stderr, self.title = source, returncode, stderr, title
        self.calls: list[list[str]] = []

    def run(self, args: list[str], on_line: Callable[[str], None], should_stop: Callable[[], bool]) -> yt.RunResult:
        self.calls.append(args)
        for line in ("[youtube] Extracting URL", f"{yt.PROGRESS_PREFIX} 250 1000 NA", f"{yt.PROGRESS_PREFIX} 1000 NA 1000"):
            on_line(line)
        if self.returncode == 0 and self.source is not None:
            out = Path(args[args.index("-o") + 1].replace("%(ext)s", "mp4"))
            shutil.copy(self.source, out)
            Path(args[args.index("--print-to-file") + 2]).write_text(json.dumps({"id": "dQw4w9WgXcQ", "title": self.title, "duration": 2}), encoding="utf-8")
        return yt.RunResult(self.returncode, self.stderr)


def start_download(settings: Settings, storage: PathResolver, url: str = "https://youtu.be/dQw4w9WgXcQ") -> tuple[IntakeService, str]:
    service = IntakeService(settings, storage)
    state, intake = service.create_youtube(url)
    assert state == "downloading"
    return service, intake["intake_id"]  # type: ignore[index]


@needs_ffmpeg
def test_a_youtube_download_is_registered_like_an_upload(settings: Settings, storage: PathResolver, worker: Worker, samples: dict[str, Path]) -> None:
    service, intake_id = start_download(settings, storage)
    fake = FakeYtDlp(samples["h264.mp4"])
    worker.ytdlp_runner = fake
    assert worker.poll_once() is True

    args = fake.calls[0]
    assert "--no-playlist" in args and "--merge-output-format" in args and args[-1] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    intake = service.get(intake_id)
    assert intake["state"] == "registered" and intake["video_id"]
    video = video_row(storage, intake["video_id"])
    assert video["source_type"] == "youtube" and video["youtube_id"] == "dQw4w9WgXcQ" and video["title"] == "A Lecture: Part 1/2"
    assert video["original_filename"] == "A Lecture_ Part 1_2.mp4"
    assert storage.physical(video["original_path"]).is_file()
    with closing(connect(storage.db_path)) as conn:
        jobs = conn.execute("SELECT job_type, status FROM jobs ORDER BY created_at").fetchall()
        progress = [json.loads(r["data"]) for r in conn.execute("SELECT data FROM job_events WHERE event_type = 'stage_progress'")]
    assert [(j["job_type"], j["status"]) for j in jobs] == [("youtube_fetch", "succeeded"), ("ingest", "queued")]
    assert progress and progress[-1]["items_done"] == 1000
    assert not storage.physical(f"local-storage/staging/{intake_id}").exists()


@needs_ffmpeg
def test_a_download_whose_bytes_are_already_in_the_library_is_a_duplicate(
    settings: Settings, storage: PathResolver, worker: Worker, samples: dict[str, Path],
) -> None:
    worker.ytdlp_runner = FakeYtDlp(samples["h264.mp4"])
    first_service, first = start_download(settings, storage, "https://youtu.be/dQw4w9WgXcQ")
    while worker.poll_once():
        pass
    second_service, second = start_download(settings, storage, "https://youtu.be/aaaaaaaaaaa")
    while worker.poll_once():
        pass
    one, two = first_service.get(first), second_service.get(second)
    assert two["state"] == "duplicate" and two["video_id"] == one["video_id"]
    with closing(connect(storage.db_path)) as conn:
        assert conn.execute("SELECT count(*) FROM videos").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM jobs WHERE job_type = 'ingest'").fetchone()[0] == 1


@pytest.mark.parametrize(("stderr", "code", "retries"), [
    ("ERROR: [youtube] abc: Video unavailable. This video has been removed by the uploader", "E_YT_UNAVAILABLE", False),
    ("ERROR: [youtube] abc: Private video. Sign in if you've been granted access", "E_YT_UNAVAILABLE", False),
    ("ERROR: [youtube] abc: Sign in to confirm your age", "E_YT_UNAVAILABLE", False),
    ("ERROR: unable to download video data: HTTP Error 403: Forbidden", "E_YT_RUNTIME", True),
    ("ERROR: [Errno 11001] getaddrinfo failed", "E_YT_RUNTIME", True),
    ("", "E_YT_RUNTIME", True),
])
def test_yt_dlp_errors_are_classified(stderr: str, code: str, retries: bool) -> None:
    got, message = yt.classify_error(stderr)
    assert got == code and message
    from wele.worker.errors import retries_automatically

    assert retries_automatically(got, 1) is retries


def test_progress_lines_are_parsed() -> None:
    assert yt.parse_progress(f"{yt.PROGRESS_PREFIX} 250 1000 NA") == 0.25
    assert yt.parse_progress(f"{yt.PROGRESS_PREFIX} 500 NA 2000") == 0.25
    assert yt.parse_progress(f"{yt.PROGRESS_PREFIX} NA NA NA") is None and yt.parse_progress("[download] 5%") is None


def test_a_failed_download_fails_the_intake_and_the_job(settings: Settings, storage: PathResolver, worker: Worker) -> None:
    service, intake_id = start_download(settings, storage)
    worker.ytdlp_runner = FakeYtDlp(None, returncode=1, stderr="ERROR: [youtube] dQw4w9WgXcQ: Video unavailable")
    worker.poll_once()
    intake = service.get(intake_id)
    assert intake["state"] == "failed" and intake["error"]["code"] == "E_YT_UNAVAILABLE"
    with closing(connect(storage.db_path)) as conn:
        job = conn.execute("SELECT status, error_code FROM jobs WHERE job_type = 'youtube_fetch'").fetchone()
    assert (job["status"], job["error_code"]) == ("failed", "E_YT_UNAVAILABLE")


def test_the_download_opens_the_guard_for_youtube_hosts_only_during_the_job(
    settings: Settings, storage: PathResolver, registry: StageRegistry, samples_or_none: Path | None = None,
) -> None:
    opened: list[tuple[tuple[str, ...], str | None]] = []

    class Guard:
        def open_for_job(self, hosts, *, job_id=None, **_):  # type: ignore[no-untyped-def]
            import contextlib

            @contextlib.contextmanager
            def block():  # type: ignore[no-untyped-def]
                opened.append((tuple(hosts), job_id))
                yield

            return block()

    start_download(settings, storage)
    worker = Worker(settings, storage, registry=registry, worker_id="worker-test", sampler=None, guard=Guard())  # type: ignore[arg-type]
    worker.ytdlp_runner = FakeYtDlp(None, returncode=1, stderr="ERROR: boom")
    worker.poll_once()
    assert len(opened) == 1 and "youtube.com" in opened[0][0] and "*.googlevideo.com" in opened[0][0] and opened[0][1]
    assert not any("example.com" in h for h in opened[0][0])
    assert SimpleNamespace is not None


def test_the_ffmpeg_watchdog_stops_a_stalled_or_runaway_run() -> None:
    """FFmpeg has no timeout of its own, and the job heartbeat keeps a stuck stage alive: the watchdog is the only brake."""
    from wele.video import media

    now = [0.0]
    guard = media.Watchdog(60.0, stall_s=10.0, min_deadline_s=100.0, clock=lambda: now[0])
    assert guard.deadline_s == 60.0 * media.REALTIME_FACTOR  # 4x the duration, above the floor
    now[0] = 9.0
    assert guard.expired() is None
    guard.tick()
    now[0] = 18.0
    assert guard.expired() is None  # progress at 9 s: only 9 s of silence
    now[0] = 19.5
    assert "no progress" in (guard.expired() or "")
    busy = media.Watchdog(None, stall_s=10.0, min_deadline_s=100.0, clock=lambda: now[0])  # unknown duration: the floor applies
    for moment in range(20, 125, 5):
        now[0] = float(moment)
        busy.tick()
    assert "ran longer" in (busy.expired() or "")
    assert "-protocol_whitelist" in media.INPUT_GUARD and "http" not in media.INPUT_GUARD[1]
