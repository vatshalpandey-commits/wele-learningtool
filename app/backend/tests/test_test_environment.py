"""The safety net in conftest: tests can talk to this PC and nothing else."""

from __future__ import annotations

import http.server
import socket
import threading
from collections.abc import Iterator

import pytest


@pytest.fixture
def local_server() -> Iterator[int]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield int(server.server_address[1])
    server.shutdown()
    server.server_close()


def test_a_name_outside_this_pc_does_not_resolve() -> None:
    with pytest.raises(socket.gaierror, match="may not use the network"):
        socket.getaddrinfo("huggingface.co", 443)


def test_a_connection_outside_this_pc_is_refused_at_once() -> None:
    for address in ("93.184.216.34", "10.0.0.5", "192.168.1.20"):
        with pytest.raises(OSError, match="may not use the network"):
            socket.create_connection((address, 80), timeout=1)
        with socket.socket() as probe:
            assert probe.connect_ex((address, 80)) != 0


def test_this_pc_still_works(local_server: int) -> None:
    import httpx

    assert httpx.get(f"http://127.0.0.1:{local_server}/", timeout=5).text == "ok"
    assert httpx.get(f"http://localhost:{local_server}/", timeout=5).text == "ok"
    assert socket.getaddrinfo("localhost", local_server)
