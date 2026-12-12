"""ADR-0034: the question models (IndicLID, BGE-M3) load in the background when the API starts and when a lecture opens."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wele.config import Settings
from wele.cpu_models import IdleModel, ModelUnavailable
from wele.qa.service import QaService
from wele.storage.paths import PathResolver


class SlowBackends:
    """Two ``IdleModel``s whose loads take ``delay_s`` and are counted, like the real IndicLID and BGE-M3."""

    def __init__(self, delay_s: float = 0.3, fail: bool = False) -> None:
        self.loads = {"lid": 0, "embed": 0}
        self.delay_s, self.fail = delay_s, fail
        self._lid: IdleModel[str] = IdleModel("query_lid.indiclid", self._loader("lid"))
        self._embed: IdleModel[str] = IdleModel("embed.bge-m3", self._loader("embed"))

    def _loader(self, name: str) -> Callable[[], str]:
        def load() -> str:
            time.sleep(self.delay_s)
            if self.fail:
                raise ModelUnavailable(f"{name} is not downloaded")
            self.loads[name] += 1
            return name
        return load

    def lid(self) -> str:
        return self._lid.get()

    def embedder(self) -> str:
        return self._embed.get()

    def close(self) -> None:
        self._lid.unload()
        self._embed.unload()


def service(settings: Settings, storage: PathResolver, backends: Any) -> QaService:
    return QaService(settings, storage, lambda: backends)


def test_warm_loads_both_models_once_in_the_background(settings: Settings, storage: PathResolver) -> None:
    backends = SlowBackends()
    qa = service(settings, storage, backends)
    began = time.monotonic()
    assert qa.warm() is True
    assert time.monotonic() - began < 0.2  # the caller does not wait for the load
    assert qa.warm() is False  # one warm-up at a time
    qa.join_warm(5)
    assert backends.loads == {"lid": 1, "embed": 1}
    assert qa.warm() is True  # loaded already: only their idle time restarts, nothing loads again
    qa.join_warm(5)
    assert backends.loads == {"lid": 1, "embed": 1}
    qa.stop()


def test_a_question_during_the_warm_up_waits_for_the_same_load(settings: Settings, storage: PathResolver) -> None:
    backends = SlowBackends(delay_s=0.5)
    qa = service(settings, storage, backends)
    qa.warm()
    time.sleep(0.1)
    results: list[str] = []
    asker = threading.Thread(target=lambda: results.append(qa.backends.lid()))
    asker.start()
    asker.join(5)
    qa.join_warm(5)
    assert results == ["lid"] and backends.loads["lid"] == 1
    qa.stop()


def test_a_model_that_is_missing_is_logged_not_raised(settings: Settings, storage: PathResolver,
                                                      caplog: pytest.LogCaptureFixture) -> None:
    qa = service(settings, storage, SlowBackends(delay_s=0.0, fail=True))
    assert qa.warm() is True
    qa.join_warm(5)
    assert "Could not load the question models ahead" in caplog.text
    qa.stop()


def test_a_stopping_service_does_not_warm(settings: Settings, storage: PathResolver) -> None:
    backends = SlowBackends()
    qa = service(settings, storage, backends)
    qa.stop()
    assert qa.warm() is False
    assert backends.loads == {"lid": 0, "embed": 0}


class CountingQa:
    def __init__(self) -> None:
        self.warmed = 0

    def warm(self) -> bool:
        self.warmed += 1
        return True

    def stop(self) -> None:
        pass


def test_opening_a_lecture_warms_only_in_the_real_api(api_client: TestClient, make_video: Callable[..., str]) -> None:
    state = api_client.app.state.wele  # type: ignore[attr-defined]
    fake = CountingQa()
    state.qa = fake
    video_id = make_video()
    assert state.warm_models is False  # tests (create_app without background work) never load real models
    assert api_client.get(f"/api/v1/videos/{video_id}").status_code == 200
    assert fake.warmed == 0
    state.warm_models = True
    assert api_client.get(f"/api/v1/videos/{video_id}").status_code == 200
    assert fake.warmed == 1
    assert api_client.get("/api/v1/videos/00000000-0000-4000-8000-000000000000").status_code == 404
    assert fake.warmed == 1  # a lecture that does not exist warms nothing
