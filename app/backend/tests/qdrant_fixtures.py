"""A real Qdrant for the tests: ``qdrant.exe`` on free loopback ports, with its storage in a temporary folder.

The tests skip when the binary is not installed (``WELE_QDRANT_EXE`` or the default ``C:\\dev\\tools\\qdrant``). The
developer's own Qdrant (port 6333) is never touched.
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest

from wele.config import DEFAULT_QDRANT_EXE
from wele.vectordb.qdrant import QdrantClient


def qdrant_exe() -> Path | None:
    path = Path(os.environ.get("WELE_TEST_QDRANT_EXE") or DEFAULT_QDRANT_EXE)
    return path if path.is_file() else None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class QdrantServer:
    def __init__(self, folder: Path) -> None:
        exe = qdrant_exe()
        assert exe is not None
        self.http_port, self.grpc_port = _free_port(), _free_port()
        self.url = f"http://127.0.0.1:{self.http_port}"
        env = {**os.environ, "QDRANT__SERVICE__HOST": "127.0.0.1", "QDRANT__SERVICE__HTTP_PORT": str(self.http_port),
               "QDRANT__SERVICE__GRPC_PORT": str(self.grpc_port), "QDRANT__STORAGE__STORAGE_PATH": str(folder / "storage"),
               "QDRANT__STORAGE__SNAPSHOTS_PATH": str(folder / "snapshots"), "QDRANT__TELEMETRY_DISABLED": "true",
               "QDRANT__LOG_LEVEL": "WARN"}
        folder.mkdir(parents=True, exist_ok=True)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        # cwd is the empty folder, so no config/config.yaml of the developer's is picked up.
        self.proc = subprocess.Popen([str(exe)], cwd=folder, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     creationflags=flags)
        self.snapshots = folder / "snapshots"
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                if httpx.get(self.url + "/readyz", timeout=1.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if self.proc.poll() is not None:
                break
            time.sleep(0.2)
        self.stop()
        pytest.fail("Qdrant did not start for the tests")

    def client(self) -> QdrantClient:
        return QdrantClient(httpx.Client(trust_env=False), self.url)

    def reset(self) -> None:
        """Delete every collection and alias, so each test starts empty."""
        with _closing(self.client()) as c:
            for alias in c.aliases():
                c.request("POST", "/collections/aliases", {"actions": [{"delete_alias": {"alias_name": alias}}]})
            for coll in (c.request("GET", "/collections") or {}).get("collections", []):
                # On Windows, Qdrant deletes a collection by renaming its folder, which fails while another program
                # (an antivirus scan of the new files) holds one open; a later test then found the old data. Retry.
                for attempt in range(5):
                    try:
                        c.delete_collection(coll["name"])
                        break
                    except Exception:  # noqa: BLE001
                        if attempt == 4:
                            raise
                        time.sleep(0.5)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class _closing:
    def __init__(self, client: QdrantClient) -> None:
        self.c = client

    def __enter__(self) -> QdrantClient:
        return self.c

    def __exit__(self, *exc: object) -> None:
        self.c.close()


@pytest.fixture(scope="session")
def qdrant_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[QdrantServer]:
    if qdrant_exe() is None:
        pytest.skip("Qdrant is not installed (set WELE_TEST_QDRANT_EXE)")
    server = QdrantServer(tmp_path_factory.mktemp("qdrant"))
    yield server
    server.stop()


@pytest.fixture
def qdrant(qdrant_server: QdrantServer) -> Iterator[QdrantServer]:
    qdrant_server.reset()
    yield qdrant_server


def client_factory(server: QdrantServer) -> Callable[[], QdrantClient]:
    return server.client
