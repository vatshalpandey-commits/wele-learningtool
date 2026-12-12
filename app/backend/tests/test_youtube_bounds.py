"""SEC-07 (ADR-0016): yt-dlp is bounded. One video, never a live stream, at most 8 hours and 8 GiB, with network
timeouts and a few retries; a video over a bound fails as unavailable (no retry)."""

from __future__ import annotations

from pathlib import Path

from wele.video import download as yt


def _args() -> list[str]:
    return yt.build_args("https://www.youtube.com/watch?v=abc", Path("C:/tmp/dl"), Path("C:/tmp/dl/meta.json"))


def _value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def test_yt_dlp_gets_one_video_never_a_playlist_or_a_live_stream() -> None:
    args = _args()
    assert "--no-playlist" in args
    assert _value(args, "--match-filters") == f"!is_live & duration <=? {yt.MAX_DURATION_S}"
    assert yt.MAX_DURATION_S == 8 * 3600


def test_yt_dlp_is_capped_in_size_and_has_network_timeouts() -> None:
    args = _args()
    assert int(_value(args, "--max-filesize")) == yt.MAX_DOWNLOAD_BYTES == 8 * 1024**3
    assert int(_value(args, "--socket-timeout")) == 30
    assert int(_value(args, "--retries")) == 3
    assert args[-1] == "https://www.youtube.com/watch?v=abc"  # the URL is the last argument, after every option
    assert _value(args, "-o").endswith("download.%(ext)s")


def test_a_video_over_a_bound_fails_as_unavailable() -> None:
    for stderr in ("ERROR: [youtube] abc: File is larger than max-filesize (9000000000 bytes > 8589934592 bytes)",
                   "[download] abc does not pass filter (!is_live & duration <=? 28800), skipping ..",
                   "ERROR: [youtube:tab] abc is a playlist"):
        code, _ = yt.classify_error(stderr)
        assert code == "E_YT_UNAVAILABLE", stderr
    assert yt.classify_error("ERROR: unable to download video data: HTTP Error 503")[0] == "E_YT_RUNTIME"
