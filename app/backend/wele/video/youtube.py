"""YouTube links (WF-01 section 1b, AC-3): recognise the URL forms, extract the video ID, refuse playlists."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlsplit

from wele.errors import WeleError

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_WATCH_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "www.youtube-nocookie.com", "youtube-nocookie.com"}
_SHORT_HOSTS = {"youtu.be", "www.youtu.be"}

# Hosts yt-dlp talks to while it downloads one video. The offline guard opens exactly these, for that job only.
DOWNLOAD_HOSTS = ("youtube.com", "*.youtube.com", "youtu.be", "*.googlevideo.com", "*.ytimg.com", "*.googleusercontent.com")


@dataclass(frozen=True)
class YoutubeLink:
    youtube_id: str
    url: str  # normalised: https://www.youtube.com/watch?v=<id>


def _bad(message: str) -> WeleError:
    return WeleError("E_VALIDATION", message, details={"errors": [{"loc": ["url"], "msg": message}]})


def parse_youtube_url(url: str) -> YoutubeLink:
    """Watch, youtu.be, shorts, live and embed links. A playlist link is refused; a video link that also
    names a playlist is taken as the single video."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise _bad("This is not a web link")
    host = parts.hostname.lower()
    segments = [s for s in parts.path.split("/") if s]
    query = parse_qs(parts.query)
    candidate: str | None = None
    if host in _SHORT_HOSTS:
        candidate = segments[0] if segments else None
    elif host in _WATCH_HOSTS:
        if segments[:1] == ["playlist"]:
            raise _bad("Playlists are not supported; add one video at a time")
        if segments[:1] == ["watch"]:
            candidate = next(iter(query.get("v") or []), None)
        elif segments[:1] in (["shorts"], ["embed"], ["live"], ["v"]) and len(segments) > 1:
            candidate = segments[1]
    else:
        raise _bad("This is not a YouTube link")
    if candidate is None or not _ID_RE.fullmatch(candidate):
        raise _bad("No YouTube video ID found in this link")
    return YoutubeLink(candidate, f"https://www.youtube.com/watch?v={candidate}")
