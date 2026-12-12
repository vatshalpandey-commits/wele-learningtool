"""Shared fixtures. Every test gets its own data root under pytest's tmp_path and never reads the
real ``.env``, the real ``local-storage/`` or the real environment of the developer."""

from __future__ import annotations

import errno
import hashlib
import ipaddress
import os
import socket
import sqlite3
import sys
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from wele.api.app import create_app
from wele.config import Settings, load_settings, reset_settings_cache
from wele.offline_guard import OfflineGuard
from wele.storage.bootstrap import prepare_storage
from wele.storage.db import connect
from wele.storage.paths import PathResolver

# Windows without Developer Mode cannot create symlinks, so huggingface_hub copies files and warns on every
# download. Set before the library is first imported (it reads this once); not relevant to what is tested.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_ENV_PREFIXES = ("WELE_",)
_ENV_NAMES = ("OneDrive", "OneDriveConsumer", "OneDriveCommercial", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
_OFFLINE_NAMES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each test starts with no WELE_* variables, no OneDrive folders, no tokens and the offline guard
    neither installed nor applied, and leaves the process the way it found it."""
    from wele import offline_guard

    for key in list(os.environ):
        if key.upper().startswith(_ENV_PREFIXES):
            monkeypatch.delenv(key)
    for key in _ENV_NAMES:
        monkeypatch.delenv(key, raising=False)
    saved = {name: os.environ.pop(name, None) for name in _OFFLINE_NAMES}
    hub_flag = getattr(sys.modules.get("huggingface_hub.constants"), "HF_HUB_OFFLINE", False)
    offline_guard.install_guard(None)
    reset_settings_cache()
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    hub = sys.modules.get("huggingface_hub.constants")
    if hub is not None:  # also when the library was first imported during the test
        hub.HF_HUB_OFFLINE = hub_flag  # type: ignore[attr-defined]
    offline_guard.install_guard(None)
    reset_settings_cache()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return load_settings(env_file=None, data_root=tmp_path / "local-storage")


@pytest.fixture
def storage(settings: Settings) -> PathResolver:
    """The data folders and a migrated database, as ``wele migrate`` leaves them."""
    return prepare_storage(settings).resolver


@pytest.fixture
def db(storage: PathResolver) -> Iterator[sqlite3.Connection]:
    conn = connect(storage.db_path)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def make_video(db: sqlite3.Connection) -> Callable[..., str]:
    """Insert a minimal video row and return its ID."""

    def _make(video_id: str | None = None, **columns: object) -> str:
        video_id = video_id or str(uuid.uuid4())
        row = {
            "video_id": video_id,
            "sha256": hashlib.sha256(video_id.encode()).hexdigest(),
            "source_type": "upload",
            "original_filename": "lecture.mp4",
            "title": "lecture",
            "size_bytes": 1234,
            "original_path": f"local-storage/videos/{video_id}/source.mp4",
        }
        row.update(columns)
        names = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        db.execute(f"INSERT INTO videos ({names}) VALUES ({marks})", tuple(row.values()))
        return video_id

    return _make


@pytest.fixture
def make_job(db: sqlite3.Connection) -> Callable[..., str]:
    """Insert a minimal job row and return its ID."""

    def _make(job_type: str = "ingest", video_id: str | None = None, **columns: object) -> str:
        job_id = str(uuid.uuid4())
        row = {"job_id": job_id, "job_type": job_type, "video_id": video_id}
        row.update(columns)
        names = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        db.execute(f"INSERT INTO jobs ({names}) VALUES ({marks})", tuple(row.values()))
        return job_id

    return _make


def _is_local(host: object) -> bool:
    if not isinstance(host, str) or host in ("", "localhost"):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _no_internet_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """WeLe makes no network calls at runtime (AD-07), and neither do its tests: a connection to anything but
    this PC fails at once. Tests that need a server start one on 127.0.0.1."""
    real_connect, real_connect_ex, real_getaddrinfo = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo

    def refuse(address: object) -> None:
        raise OSError(errno.ENETUNREACH, f"the tests may not use the network (tried {address!r})")

    def connect(self: socket.socket, address: object) -> None:
        if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and not _is_local(address[0]):
            refuse(address)
        return real_connect(self, address)  # type: ignore[arg-type]

    def connect_ex(self: socket.socket, address: object) -> int:
        if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and not _is_local(address[0]):
            return errno.ENETUNREACH
        return real_connect_ex(self, address)  # type: ignore[arg-type]

    def getaddrinfo(host: object, *args: object, **kwargs: object) -> object:
        if not _is_local(host):
            raise socket.gaierror(socket.EAI_NONAME, f"the tests may not use the network (tried to look up {host!r})")
        return real_getaddrinfo(host, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


API_BASE = "http://127.0.0.1:8000"
TEST_TOKEN = "test-token-" + "t" * 32


@pytest.fixture(autouse=True)
def _signed_in_test_clients(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """The API answers only to its session token (ADR-0017). Each test gets a token file of its own (never the
    developer's real one in %LOCALAPPDATA%), and every ``TestClient`` sends the token unless a test removes the header
    (``client.headers.pop("x-wele-token")``) to check the signed-out behaviour."""
    from wele import auth

    path = tmp_path_factory.mktemp("token") / "api.token"
    path.write_text(TEST_TOKEN + "\n", encoding="ascii")
    monkeypatch.setattr(auth, "default_token_path", lambda: path)
    original = TestClient.__init__

    def signed_in(self: TestClient, *args: object, **kwargs: object) -> None:
        headers = {auth.HEADER: TEST_TOKEN, **dict(kwargs.pop("headers", None) or {})}  # type: ignore[call-overload]
        original(self, *args, headers=headers, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(TestClient, "__init__", signed_in)


@pytest.fixture
def api_client(settings: Settings) -> Iterator[TestClient]:
    """The whole API over a temporary data root (Qdrant and Ollama pointed at a closed port)."""
    local = settings.model_copy(update={"qdrant_url": "http://127.0.0.1:1", "ollama_url": "http://127.0.0.1:1"})
    app = create_app(local, guard=OfflineGuard(enabled=True, db_path=PathResolver.from_settings(local).db_path))
    with TestClient(app, base_url=API_BASE) as client:
        yield client


# ADR-0027: the `live` marker ---------------------------------------------------------------------------------------

LIVE_MODULES = ("_live", "_integration")
LIVE_NAME_WORDS = ("real_", "_real", "live_")
LIVE_SKIP_WORDS = ("not downloaded", "local cache", "setup models", "wele_test_media_dir", "not running")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark the tests that need real models, the GPU or real media as ``live``, so ``pytest -m "not live"`` runs the
    rest quickly (the full run stays the release gate)."""
    for item in items:
        module = item.module.__name__ if item.module is not None else ""  # type: ignore[attr-defined]
        reasons = " ".join(str(m.kwargs.get("reason", "")) for m in item.iter_markers("skipif")).lower()
        if module.endswith(LIVE_MODULES) or any(word in item.name for word in LIVE_NAME_WORDS) \
                or any(word in reasons for word in LIVE_SKIP_WORDS):
            item.add_marker(pytest.mark.live)
