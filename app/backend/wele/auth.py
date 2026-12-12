"""The session token of this installation (ADR-0017, REST_API "Sign-in").

The API answers ``/api`` and ``/media`` only to a caller that proves it runs as the Windows user who owns this
installation. The proof is one secret, the *token*:

* it lives in ``%LOCALAPPDATA%\\WeLe\\api.token``. A user profile is private to its Windows account, so another account
  on the same PC can reach the port but cannot read the file. It is deliberately not under the data root, whose folder
  may be readable by other accounts;
* a browser holds it in an ``HttpOnly; SameSite=Strict`` cookie, which it gets once by opening a single-use link (a
  *nonce*) that the launcher or ``wele open`` asks the API for;
* the launcher, the command line and the tests send it in the ``X-WeLe-Token`` header.

What it does not do: a program that runs as the same Windows user can read the file, exactly as it can read the
database and the videos. No HTTP scheme changes that (risk R23).

The token is never logged, never put in a URL and never included in an error message.
"""

from __future__ import annotations

import hmac
import os
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

HEADER = "x-wele-token"
COOKIE = "wele_session"
COOKIE_MAX_AGE_S = 400 * 86400  # browsers cap a cookie's life at 400 days
NONCE_TTL_S = 60.0
MAX_NONCES = 16
_TOKEN_BYTES = 32


def default_token_path() -> Path:
    """``%LOCALAPPDATA%\\WeLe\\api.token`` (``~/.local/share/wele/api.token`` where there is no LOCALAPPDATA)."""
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / "WeLe" / "api.token"
    return Path.home() / ".local" / "share" / "wele" / "api.token"


def token_path(settings: Any = None) -> Path:
    """Where the token is: ``WELE_TOKEN_FILE`` when set (tests, unusual installs), else :func:`default_token_path`."""
    chosen = getattr(settings, "token_file", None)
    return Path(chosen) if chosen else default_token_path()


def _usable(text: str) -> bool:
    return 32 <= len(text) <= 200 and all(c.isalnum() or c in "-_" for c in text)


def read_token(path: Path) -> str | None:
    """The stored token, or None when there is none (or the file does not hold one)."""
    try:
        text = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return text if _usable(text) else None


def _write(path: Path, token: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # owner-only where the OS has modes
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as handle:
            handle.write(token + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_or_create_token(path: Path) -> str:
    """The installation's token; created on first use. The API, the launcher and the CLI all call this, so whichever
    starts first creates it and the others read the same one."""
    existing = read_token(path)
    if existing is not None:
        return existing
    _write(path, secrets.token_urlsafe(_TOKEN_BYTES))
    stored = read_token(path)  # read back: two processes starting at once agree on whichever rename came last
    if stored is None:
        raise OSError(f"The session token could not be stored in {path}")
    return stored


def reset_token(path: Path) -> str:
    """A new token (``wele auth reset``). Every browser and tool holding the old one is signed out once the API restarts."""
    _write(path, secrets.token_urlsafe(_TOKEN_BYTES))
    stored = read_token(path)
    if stored is None:
        raise OSError(f"The session token could not be stored in {path}")
    return stored


def same(supplied: str | None, expected: str) -> bool:
    """Constant-time comparison; an empty or missing value never matches."""
    if not supplied:
        return False
    return hmac.compare_digest(supplied.encode("utf-8", "replace"), expected.encode("utf-8"))


class NonceStore:
    """Single-use sign-in codes. One is valid for 60 seconds and for one browser; at most 16 wait at a time (the oldest
    is dropped), so a caller that already has the token cannot fill memory with them either."""

    def __init__(self, *, ttl_s: float = NONCE_TTL_S, clock: Callable[[], float] = time.monotonic) -> None:
        self._ttl_s, self._clock = ttl_s, clock
        self._lock = threading.Lock()
        self._expiry: dict[str, float] = {}

    @property
    def ttl_s(self) -> float:
        return self._ttl_s

    def issue(self) -> str:
        nonce = secrets.token_urlsafe(24)
        now = self._clock()
        with self._lock:
            self._expiry = {n: t for n, t in self._expiry.items() if t > now}
            while len(self._expiry) >= MAX_NONCES:
                self._expiry.pop(next(iter(self._expiry)))
            self._expiry[nonce] = now + self._ttl_s
        return nonce

    def redeem(self, nonce: str | None) -> bool:
        """True exactly once for a nonce that was issued and has not expired."""
        if not nonce:
            return False
        with self._lock:
            found = next((n for n in self._expiry if hmac.compare_digest(n.encode(), nonce.encode("utf-8", "replace"))), None)
            if found is None:
                return False
            expires = self._expiry.pop(found)
        return expires > self._clock()


def plain_url(port: int) -> str:
    return f"http://localhost:{port}"


def browser_url(port: int, token: str | None, *, post: Callable[..., Any] | None = None) -> str:
    """The address to open in a browser: a single-use sign-in link when the API hands one out, else the plain address
    (the app then shows its signed-out screen, which says what to do). The token travels in a header, never in the URL."""
    if not token:
        return plain_url(port)
    try:
        if post is None:
            from wele.offline_guard import OfflineGuard

            with OfflineGuard(enabled=True).http_client("sign-in", timeout=5.0) as client:
                response = client.post(f"http://127.0.0.1:{port}/auth/nonce", headers={HEADER: token})
        else:
            response = post(f"http://127.0.0.1:{port}/auth/nonce", headers={HEADER: token})
        if response.status_code != 200:
            return plain_url(port)
        nonce = str(response.json()["nonce"])
    except Exception:  # noqa: BLE001  (not running, an older API, a bad answer: the plain address still opens the app)
        return plain_url(port)
    return f"{plain_url(port)}/auth?once={nonce}"
