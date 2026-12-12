"""The real ``huggingface_hub`` library, driven by ``HuggingFaceHub`` against a fake Hub on localhost.

Real downloads are off limits here (tens of GB, a personal token), so a tiny server speaks the part of the
Hugging Face HTTP API that ``snapshot_download`` uses. That proves the adapter works with the installed
library (dry-run listing, byte progress, gated access, offline completeness), without any internet."""

from __future__ import annotations

import hashlib
import http.server
import json
import threading
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from wele.config import Settings
from wele.setup_models import (
    FIX_INTERNET,
    AccessDenied,
    HuggingFaceHub,
    SetupError,
    gated_fix,
    run_setup,
)
from wele.storage.db import connect
from wele.storage.paths import PathResolver

GOOD_TOKEN = "hf_ok_token"
FILES = {"config.json": b'{"hidden_size": 8}', "model.bin": b"w" * 3000, "onnx/model.onnx": b"o" * 5000}
SELECTED = len(FILES["config.json"]) + len(FILES["model.bin"])  # what is left without onnx/*
IGNORE = ("onnx/*",)


def commit(repo: str) -> str:
    return hashlib.sha1(repo.encode()).hexdigest()


class FakeHubServer:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str]] = []
        self.broken: set[str] = set()
        handler = self._handler()
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _reply(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None, head: bool = False) -> None:
                self.send_response(status)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                if "Content-Length" not in (headers or {}):
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head:
                    self.wfile.write(body)

            def _route(self, head: bool) -> None:
                path = self.path.split("?")[0]
                outer.requests.append((self.command, path))
                parts = path.strip("/").split("/")
                repo = "/".join(parts[2:4]) if parts[:2] == ["api", "models"] else "/".join(parts[:2])
                if repo in outer.broken:
                    return self._reply(500, b'{"error": "boom"}', head=head)
                if repo not in ("org/model", "org/gated"):
                    return self._reply(404, b'{"error": "Repository not found"}',
                                       {"X-Error-Code": "RepoNotFound", "X-Error-Message": "Repository not found"}, head)
                if repo == "org/gated" and self.headers.get("Authorization") != f"Bearer {GOOD_TOKEN}":
                    message = "Access to model org/gated is restricted. You must have access to it and be authenticated."
                    return self._reply(401, json.dumps({"error": message}).encode(),
                                       {"X-Error-Code": "GatedRepo", "X-Error-Message": message}, head)
                if path.endswith("/auth-check"):
                    return self._reply(200, b"OK", head=head)
                if "/revision/" in path:
                    body = {"id": repo, "sha": commit(repo), "private": False, "gated": repo == "org/gated",
                            "siblings": [{"rfilename": name} for name in FILES]}
                    return self._reply(200, json.dumps(body).encode(), {"Content-Type": "application/json"}, head)
                if "/tree/" in path:
                    tree = [{"type": "file", "oid": hashlib.sha1(data).hexdigest(), "size": len(data), "path": name}
                            for name, data in FILES.items()]
                    return self._reply(200, json.dumps(tree).encode(), {"Content-Type": "application/json"}, head)
                if "/resolve/" in path:
                    name = path.split("/resolve/", 1)[1].split("/", 1)[1]
                    if name in FILES:
                        data = FILES[name]
                        headers = {"ETag": '"' + hashlib.sha256(data).hexdigest()[:32] + '"', "X-Repo-Commit": commit(repo),
                                   "Content-Type": "application/octet-stream", "Accept-Ranges": "bytes"}
                        if head:
                            return self._reply(200, b"", {**headers, "Content-Length": str(len(data))}, True)
                        return self._reply(200, data, headers)
                return self._reply(404, b"{}", {"X-Error-Code": "EntryNotFound"}, head)

            def do_GET(self) -> None:  # noqa: N802
                self._route(False)

            def do_HEAD(self) -> None:  # noqa: N802
                self._route(True)

            def log_message(self, *args: object) -> None:
                pass

        return Handler


@pytest.fixture
def fake_hub() -> Iterator[FakeHubServer]:
    server = FakeHubServer()
    yield server
    server.stop()


@pytest.fixture
def hub(fake_hub: FakeHubServer, tmp_path: Path) -> HuggingFaceHub:
    return HuggingFaceHub(endpoint=fake_hub.url, cache_dir=tmp_path / "hf-cache")


# Listing and downloading --------------------------------------------------------------------------------

def test_plan_lists_what_would_be_downloaded(hub: HuggingFaceHub) -> None:
    everything = hub.plan("org/model", (), None)
    assert (everything.commit, everything.total_bytes, everything.missing_bytes) == (commit("org/model"), 3000 + 5000 + 18, 3000 + 5000 + 18)
    trimmed = hub.plan("org/model", IGNORE, None)
    assert trimmed.total_bytes == SELECTED == trimmed.missing_bytes, "ignore patterns leave the big extra files out"


def test_download_fills_the_cache_and_reports_each_byte_once(hub: HuggingFaceHub, tmp_path: Path) -> None:
    counted: list[int] = []
    revision = hub.download("org/model", IGNORE, None, counted.append)
    assert revision == commit("org/model")
    snapshot = tmp_path / "hf-cache" / "models--org--model" / "snapshots" / revision
    assert sorted(p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()) == ["config.json", "model.bin"]
    assert sum(counted) == SELECTED, "the library's duplicate 'Reconstructing' bar must not double the count"


def test_after_a_download_nothing_is_missing(hub: HuggingFaceHub) -> None:
    hub.download("org/model", IGNORE, None, lambda n: None)
    plan = hub.plan("org/model", IGNORE, None)
    assert plan.missing_bytes == 0 and plan.total_bytes == SELECTED


def test_the_cache_check_needs_the_same_file_selection_as_the_download(hub: HuggingFaceHub) -> None:
    assert hub.cached_revision("org/model", IGNORE) is None
    hub.download("org/model", IGNORE, None, lambda n: None)
    assert hub.cached_revision("org/model", IGNORE) == commit("org/model")
    # The library calls a snapshot that skipped files incomplete for any other selection. The adapter must
    # therefore be given the patterns, or a model with ignore patterns would never count as cached offline.
    assert hub.cached_revision("org/model", ()) is None


def test_the_cache_check_uses_no_network(hub: HuggingFaceHub, fake_hub: FakeHubServer) -> None:
    hub.download("org/model", IGNORE, None, lambda n: None)
    fake_hub.requests.clear()
    fake_hub.stop()  # the internet goes away
    assert hub.cached_revision("org/model", IGNORE) == commit("org/model")
    assert fake_hub.requests == []


def test_the_default_cache_is_the_librarys_own() -> None:
    from huggingface_hub import constants

    assert HuggingFaceHub().cache_dir() == Path(constants.HF_HUB_CACHE)


# Gated access -------------------------------------------------------------------------------------------

def test_a_public_repository_needs_no_token(hub: HuggingFaceHub) -> None:
    hub.check_access("org/model", None)


@pytest.mark.parametrize("token", [None, "hf_wrong"])
def test_a_gated_repository_refuses_a_missing_or_wrong_token(hub: HuggingFaceHub, token: str | None) -> None:
    with pytest.raises(AccessDenied, match="gated") as caught:
        hub.check_access("org/gated", token)
    assert caught.value.fix == gated_fix("org/gated")
    with pytest.raises(AccessDenied):
        hub.plan("org/gated", (), token)
    with pytest.raises(AccessDenied):
        hub.download("org/gated", (), token, lambda n: None)


def test_a_gated_repository_accepts_the_right_token(hub: HuggingFaceHub) -> None:
    hub.check_access("org/gated", GOOD_TOKEN)
    assert hub.plan("org/gated", (), GOOD_TOKEN).commit == commit("org/gated")
    assert hub.download("org/gated", (), GOOD_TOKEN, lambda n: None) == commit("org/gated")


# Things going wrong -------------------------------------------------------------------------------------

def test_an_unknown_repository_is_reported(hub: HuggingFaceHub) -> None:
    with pytest.raises(SetupError, match="not found") as caught:
        hub.plan("org/nope", (), None)
    assert "WELE_MODEL_" in (caught.value.fix or "")


def test_a_server_error_is_reported_with_the_internet_fix(hub: HuggingFaceHub, fake_hub: FakeHubServer) -> None:
    fake_hub.broken.add("org/model")
    with pytest.raises(SetupError, match="Listing org/model failed") as caught:
        hub.plan("org/model", (), None)
    assert caught.value.fix == FIX_INTERNET
    with pytest.raises(SetupError, match="Downloading org/model failed") as downloading:
        hub.download("org/model", (), None, lambda n: None)
    assert "resumes the download" in (downloading.value.fix or "")


def test_no_internet_at_all_is_reported(tmp_path: Path) -> None:
    dead = HuggingFaceHub(endpoint="http://127.0.0.1:1", cache_dir=tmp_path / "c")
    with pytest.raises(SetupError) as caught:
        dead.plan("org/model", (), None)
    assert caught.value.fix == FIX_INTERNET and not isinstance(caught.value, AccessDenied)


# The whole command, with the real library ---------------------------------------------------------------

class NoOllama:
    def tags(self) -> dict[str, str]:
        raise SetupError("not used in this test")

    def pull(self, name, on_progress) -> None:  # type: ignore[no-untyped-def]
        raise AssertionError("not used")


def test_setup_downloads_records_and_then_works_offline(
    settings: Settings, storage: PathResolver, hub: HuggingFaceHub, fake_hub: FakeHubServer
) -> None:
    custom = settings.model_copy(update={"model_embed_bge_m3": "org/model"})  # BGE-M3 skips onnx/* (see the registry)
    first = run_setup(custom, only=["embed.bge-m3"], hub=hub, ollama=NoOllama())
    assert first.ok and [(r.model_key, r.status) for r in first.results] == [("embed.bge-m3", "downloaded")]

    with closing(connect(storage.db_path)) as conn:
        assert conn.execute("SELECT revision FROM models WHERE model_key = 'embed.bge-m3'").fetchone()[0] == commit("org/model")

    fake_hub.stop()  # the internet goes away; the models are complete and recorded
    second = run_setup(custom, only=["embed.bge-m3"], hub=hub, ollama=NoOllama())
    assert second.ok and [(r.model_key, r.status) for r in second.results] == [("embed.bge-m3", "present")]


def test_setup_stops_before_downloading_when_the_gated_terms_are_not_accepted(
    settings: Settings, hub: HuggingFaceHub, fake_hub: FakeHubServer
) -> None:
    custom = settings.model_copy(update={"model_asr_indicconformer_600m": "org/gated"})
    refused = run_setup(custom, only=["asr.indicconformer-600m"], hub=hub, ollama=NoOllama())
    assert not refused.ok and refused.preflight_problems
    assert not any("/resolve/" in path for _, path in fake_hub.requests), "no file was fetched"

    accepted = run_setup(custom, token=GOOD_TOKEN, only=["asr.indicconformer-600m"], hub=hub, ollama=NoOllama())
    assert accepted.ok and accepted.results[0].status == "downloaded"
    assert all(GOOD_TOKEN not in repr(vars(r)) for r in accepted.results)
