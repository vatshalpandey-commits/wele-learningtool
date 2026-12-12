"""The ``ocr.surya`` download hook with a fake downloader: present, downloaded, failed. No network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from wele.config import load_settings
from wele.registry import get_download_hook, get_spec, load_download_hooks
from wele.setup_models import DownloadContext
from wele.vision import ocr


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from surya.settings import settings

    monkeypatch.setattr(settings, "MODEL_CACHE_DIR", str(tmp_path / "surya-cache"))
    return tmp_path / "surya-cache"


def fake_download(calls: list[str], *, fail: bool = False) -> Any:
    def download(remote: str, local: str) -> None:
        calls.append(remote)
        if fail:
            raise OSError("connection reset")
        folder = Path(local)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.safetensors").write_bytes(b"x" * 100)
        (folder / "manifest.json").write_text(json.dumps({"files": ["model.safetensors", "manifest.json"]}), encoding="utf-8")

    return download


def context(events: list[Any]) -> DownloadContext:
    spec = get_spec("ocr.surya")
    return DownloadContext(spec, spec.model_id, load_settings(env_file=None), None, events.append)


def test_the_hook_is_registered() -> None:
    load_download_hooks()
    assert get_download_hook("ocr.surya") is not None


def test_download_then_present(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import surya.common.s3 as s3

    from wele.vision.setup_hook import surya_hook

    calls: list[str] = []
    monkeypatch.setattr(s3, "download_directory", fake_download(calls))
    events: list[Any] = []
    outcome = surya_hook(context(events))
    assert outcome.status == "downloaded" and outcome.size_bytes and outcome.size_bytes >= 200
    assert sorted(calls) == sorted(c.replace("s3://", "") for c in ocr.surya_checkpoints().values())
    assert outcome.revision == ocr.surya_revision() and ocr.surya_complete()
    again = surya_hook(context(events))
    assert again.status == "present" and len(calls) == 2  # safe to run again: nothing downloaded


def test_a_failed_download_says_how_to_fix_it(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import surya.common.s3 as s3

    from wele.vision import setup_hook
    from wele.vision.setup_hook import surya_hook

    monkeypatch.setattr(setup_hook, "RETRY_DELAY_S", 0.0)
    calls: list[str] = []
    monkeypatch.setattr(s3, "download_directory", fake_download(calls, fail=True))
    outcome = surya_hook(context([]))
    assert outcome.status == "failed" and "connection reset" in outcome.message and "--only ocr.surya" in (outcome.fix or "")
    assert len(calls) == setup_hook.ATTEMPTS  # tried again before giving up
    assert not ocr.surya_complete()


def test_a_dropped_connection_is_tried_again(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import surya.common.s3 as s3

    from wele.vision import setup_hook

    monkeypatch.setattr(setup_hook, "RETRY_DELAY_S", 0.0)
    calls: list[str] = []
    good = fake_download(calls)

    def flaky(remote: str, local: str) -> None:
        if len(calls) == 0 and not getattr(flaky, "failed", False):
            flaky.failed = True  # type: ignore[attr-defined]
            raise TimeoutError("read timed out")
        good(remote, local)

    monkeypatch.setattr(s3, "download_directory", flaky)
    outcome = setup_hook.surya_hook(context([]))
    assert outcome.status == "downloaded" and ocr.surya_complete()


def test_surya_gets_a_timeout_only_while_the_hook_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests
    import surya.common.s3 as s3

    from wele.vision import setup_hook

    seen: dict[str, Any] = {}
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: seen.update(kwargs))
    with setup_hook._timeouts():
        s3.requests.get("https://example.invalid", stream=True)
    assert seen["timeout"] == setup_hook.TIMEOUT_S and seen["stream"] is True
    assert s3.requests is requests
