from __future__ import annotations

import http.server
import json
import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing
from typing import Any

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from wele import PIPELINE_VERSION, __version__
from wele.api import settings_validation
from wele.api.app import create_app
from wele.api.errors import HTTP_STATUS
from wele.api.security import JsonRoute
from wele.config import Settings, load_settings
from wele.contracts import api
from wele.contracts.validate import validate
from wele.offline_guard import OfflineGuard
from wele.registry import REGISTRY
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.system import GpuInfo

BASE = "http://127.0.0.1:8000"
JSON = {"content-type": "application/json"}
DEFAULT_SETTINGS: dict[str, Any] = {
    "foreign_models_policy": "evict",
    "near_duplicate_threshold": 0.9,
    "storage_budget_gb": None,
    "storage_warn_pct": 80,
    "archive_root": None,
    "romanized_answers": "native",
    "rerank_enabled": False,
    "offline_guard_enabled": True,
    "voice_auto_send": False,
    "watch_folder": None,
    "backup_folder": None,
    "backup_time": None,
    "backup_keep": 7,
    "qa_history_days": None,  # ADR-0023
    "backup_include_media": False,  # ADR-0026
    "ui_locale": None,  # ADR-0028
}


@pytest.fixture
def settings(tmp_path):  # type: ignore[no-untyped-def]
    # a port nothing listens on, so Qdrant and Ollama read as "not running" on every machine
    return load_settings(
        env_file=None,
        data_root=tmp_path / "local-storage",
        qdrant_url="http://127.0.0.1:1",
        ollama_url="http://127.0.0.1:1",
    )


@pytest.fixture(autouse=True)
def quick_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    # A closed loopback port takes Windows about 2 s to refuse; a short probe timeout reads it as down at once.
    monkeypatch.setattr("wele.api.health._PROBE_TIMEOUT_S", 0.3)


@pytest.fixture
def guard(settings: Settings) -> OfflineGuard:
    return OfflineGuard(enabled=True, db_path=PathResolver.from_settings(settings).db_path)


@pytest.fixture
def app(settings: Settings, guard: OfflineGuard) -> Iterator[FastAPI]:
    yield create_app(settings, guard=guard)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app, base_url=BASE) as test_client:
        yield test_client


def assert_error(response: Any, status: int, code: str) -> dict[str, Any]:
    """The body is the Error envelope of api.schema.json, with the expected status and code."""
    assert response.status_code == status, response.text
    body = response.json()
    validate("api.schema.json", "Error", body)
    assert body["error"]["code"] == code
    assert HTTP_STATUS[code] == status or code == "E_VALIDATION"  # 405 also reads E_VALIDATION
    return body  # type: ignore[no-any-return]


# Health ---------------------------------------------------------------------------------------------------

def test_health_matches_the_contract(client: TestClient, settings: Settings) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    validate("api.schema.json", "Health", body)
    api.Health.model_validate(body)
    assert body["version"] == __version__ and body["pipeline_version"] == PIPELINE_VERSION
    assert body["services"]["sqlite"] == {"status": "ok", "detail": "schema version 4"}
    assert body["disk_free_bytes"] > 0
    assert set(body["services"]) == {"sqlite", "qdrant", "ollama", "ffmpeg", "gpu"}


def test_health_reports_the_offline_guard_self_test(client: TestClient) -> None:
    guard = client.get("/api/v1/health").json()["offline_guard"]
    assert guard["enabled"] is True
    assert guard["last_self_test_at"].endswith("Z")  # the self-test ran at startup and passed
    assert guard["blocked_last_24h"] == 0


def test_services_that_are_not_running_are_unavailable_and_the_status_is_degraded(client: TestClient) -> None:
    body = client.get("/api/v1/health").json()
    assert body["services"]["qdrant"]["status"] == "unavailable"
    assert "nothing is listening at http://127.0.0.1:1" in body["services"]["qdrant"]["detail"]
    assert body["services"]["ollama"]["status"] == "unavailable"
    assert body["status"] == "degraded"  # sqlite is fine, the rest is not


@pytest.fixture
def fake_services() -> Iterator[str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            payload = b"all shards are ready" if self.path == "/readyz" else b'{"version": "0.40.14"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_health_is_ok_when_everything_answers(
    tmp_path, fake_services: str, monkeypatch: pytest.MonkeyPatch  # type: ignore[no-untyped-def]
) -> None:
    settings = load_settings(
        env_file=None, data_root=tmp_path / "local-storage", qdrant_url=fake_services, ollama_url=fake_services
    )
    monkeypatch.setattr("wele.api.health.find_executable", lambda name, configured=None: tmp_path / "ffmpeg.exe")
    monkeypatch.setattr(
        "wele.api.health.read_gpu_info", lambda: GpuInfo("RTX 5070 Ti Laptop GPU", "621.01", 12227, "12.0", "13.0")
    )
    guard = OfflineGuard(enabled=True, db_path=PathResolver.from_settings(settings).db_path)
    with TestClient(create_app(settings, guard=guard), base_url=BASE) as test_client:
        body = test_client.get("/api/v1/health").json()
    validate("api.schema.json", "Health", body)
    assert body["status"] == "ok"
    assert all(service["status"] == "ok" for service in body["services"].values())
    assert body["services"]["gpu"]["detail"] == "RTX 5070 Ti Laptop GPU, driver 621.01"


def test_health_is_down_when_sqlite_is_not_working(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from wele.api.state import ApiState

    def broken(self: ApiState) -> Any:
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(ApiState, "db", broken)
    body = client.get("/api/v1/health").json()
    validate("api.schema.json", "Health", body)
    assert body["status"] == "down"
    assert body["services"]["sqlite"]["status"] == "unavailable"


def test_a_failed_self_test_degrades_health_and_clears_the_timestamp(
    settings: Settings, guard: OfflineGuard, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(OfflineGuard, "_enforce", lambda self, component, request, record=True: None)  # a broken guard
    with TestClient(create_app(settings, guard=guard), base_url=BASE) as test_client:
        body = test_client.get("/api/v1/health").json()
    assert body["status"] == "degraded"
    assert body["offline_guard"]["enabled"] is True and body["offline_guard"]["last_self_test_at"] is None


def test_health_counts_blocked_attempts(client: TestClient, guard: OfflineGuard) -> None:
    with guard.http_client("huggingface_hub") as http, pytest.raises(Exception, match="Offline guard"):
        http.get("https://huggingface.co/x")
    assert client.get("/api/v1/health").json()["offline_guard"]["blocked_last_24h"] == 1


def test_a_switched_off_guard_is_reported(settings: Settings) -> None:
    guard = OfflineGuard(enabled=False)
    with TestClient(create_app(settings, guard=guard), base_url=BASE) as test_client:
        body = test_client.get("/api/v1/health").json()
    assert body["offline_guard"] == {"enabled": False, "last_self_test_at": None, "blocked_last_24h": 0}


# Models ---------------------------------------------------------------------------------------------------

def test_models_lists_the_registry(client: TestClient) -> None:
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    models = response.json()
    assert [m["model_key"] for m in models] == [spec.model_key for spec in REGISTRY]
    for model in models:
        validate("api.schema.json", "ModelInfo", model)
        assert model["revision"] == "unresolved" and model["active"] is True
    by_key = {m["model_key"]: m for m in models}
    assert by_key["embed.bge-m3"] == {
        "model_key": "embed.bge-m3", "role": "embed", "provider": "transformers", "model_id": "BAAI/bge-m3",
        "revision": "unresolved", "precision": "float16", "active": True,
    }
    assert by_key["vlm.qwen3.5-9b"]["provider"] == "ollama" and by_key["vlm.qwen3.5-9b"]["precision"] is None


# Settings -------------------------------------------------------------------------------------------------

def test_settings_default_to_the_documented_values(client: TestClient) -> None:
    response = client.get("/api/v1/settings")
    assert response.status_code == 200
    validate("api.schema.json", "Settings", response.json())
    assert response.json() == DEFAULT_SETTINGS


def test_patch_changes_only_the_named_settings_and_persists_them(
    client: TestClient, settings: Settings, guard: OfflineGuard
) -> None:
    response = client.patch(
        "/api/v1/settings", json={"near_duplicate_threshold": 0.85, "rerank_enabled": True, "storage_budget_gb": 120}
    )
    assert response.status_code == 200
    validate("api.schema.json", "Settings", response.json())
    expected = {**DEFAULT_SETTINGS, "near_duplicate_threshold": 0.85, "rerank_enabled": True, "storage_budget_gb": 120}
    assert response.json() == expected
    assert client.get("/api/v1/settings").json() == expected
    # a second patch leaves the first one alone, and null clears a nullable setting
    assert client.patch("/api/v1/settings", json={"storage_budget_gb": None, "romanized_answers": "latin"}).json() == {
        **expected, "storage_budget_gb": None, "romanized_answers": "latin",
    }
    # "restart": a new app over the same data folder sees the stored values
    with TestClient(create_app(settings, guard=guard), base_url=BASE) as restarted:
        assert restarted.get("/api/v1/settings").json()["rerank_enabled"] is True


def test_only_changed_settings_are_stored(client: TestClient, storage: PathResolver) -> None:
    client.patch("/api/v1/settings", json={"voice_auto_send": True})
    with closing(connect(storage.db_path)) as conn:
        rows = conn.execute("SELECT key, value, updated_at FROM app_settings").fetchall()
    assert [(r["key"], json.loads(r["value"])) for r in rows] == [("voice_auto_send", True)]
    assert rows[0]["updated_at"].endswith("Z")


@pytest.mark.parametrize(
    "patch",
    [
        {"backup_time": "07:30"}, {"backup_time": None}, {"backup_keep": 30}, {"storage_warn_pct": 50},
        {"storage_warn_pct": 99}, {"near_duplicate_threshold": 0.8}, {"near_duplicate_threshold": 0.98},
        {"storage_budget_gb": 10}, {"foreign_models_policy": "wait"}, {"archive_root": None},  # a real folder is checked in test_library_maintenance
        {"backup_folder": None},  # the operations module checks the folder exists; real folders are tested in test_operations
    ],
)
def test_every_documented_setting_accepts_its_boundary_values(client: TestClient, patch: dict[str, Any]) -> None:
    response = client.patch("/api/v1/settings", json=patch)
    assert response.status_code == 200, response.text
    assert {k: response.json()[k] for k in patch} == patch


def test_the_watch_folder_must_be_a_real_folder_outside_onedrive(client: TestClient, tmp_path: Any) -> None:
    """The watch-folder rule is registered elsewhere; the folder has to exist, so this one is made here (more cases: test_watch.py)."""
    folder = tmp_path / "Inbox"
    folder.mkdir()
    response = client.patch("/api/v1/settings", json={"watch_folder": str(folder)})
    assert response.status_code == 200 and response.json()["watch_folder"] == str(folder)
    assert_error(client.patch("/api/v1/settings", json={"watch_folder": "C:\\No\\Such\\Folder"}), 422, "E_VALIDATION")


BAD_PATCHES = [
    pytest.param({}, "non-empty", id="empty"),
    pytest.param({"near_duplicate_threshold": 0.79}, "near_duplicate_threshold", id="threshold-low"),
    pytest.param({"near_duplicate_threshold": 0.99}, "near_duplicate_threshold", id="threshold-high"),
    pytest.param({"near_duplicate_threshold": "0.9"}, "near_duplicate_threshold", id="threshold-string"),
    pytest.param({"near_duplicate_threshold": None}, "near_duplicate_threshold", id="threshold-null"),
    pytest.param({"storage_warn_pct": 49}, "storage_warn_pct", id="warn-low"),
    pytest.param({"storage_warn_pct": 100}, "storage_warn_pct", id="warn-high"),
    pytest.param({"storage_warn_pct": 80.5}, "storage_warn_pct", id="warn-float"),
    pytest.param({"storage_budget_gb": 9}, "storage_budget_gb", id="budget-low"),
    pytest.param({"foreign_models_policy": "ignore"}, "foreign_models_policy", id="policy"),
    pytest.param({"romanized_answers": True}, "romanized_answers", id="romanized-type"),
    pytest.param({"rerank_enabled": "yes"}, "rerank_enabled", id="rerank-type"),
    pytest.param({"offline_guard_enabled": 1}, "offline_guard_enabled", id="guard-int"),
    pytest.param({"backup_time": "25:00"}, "backup_time", id="time-hour"),
    pytest.param({"backup_time": "7:30"}, "backup_time", id="time-format"),
    pytest.param({"backup_keep": 0}, "backup_keep", id="keep-low"),
    pytest.param({"backup_keep": 31}, "backup_keep", id="keep-high"),
    pytest.param({"archive_root": "x" * 241}, "archive_root", id="archive-long"),
    pytest.param({"unknown_setting": True}, "unknown_setting", id="unknown"),
    pytest.param({"rerank_enabled": True, "unknown_setting": 1}, "unknown_setting", id="valid-plus-unknown"),
    pytest.param([1, 2], "type", id="array"),
    pytest.param("text", "type", id="string"),
    pytest.param(None, "type", id="null"),
]


@pytest.mark.parametrize(("patch", "mentions"), BAD_PATCHES)
def test_patch_validates_its_input(client: TestClient, patch: Any, mentions: str) -> None:
    before = client.get("/api/v1/settings").json()
    response = client.patch("/api/v1/settings", content=json.dumps(patch), headers=JSON)
    body = assert_error(response, 422, "E_VALIDATION")
    assert body["error"]["details"]["errors"], "details.errors lists what is wrong"
    assert all({"loc", "msg"} <= set(item) for item in body["error"]["details"]["errors"])
    assert mentions in response.text or mentions == "type"
    assert client.get("/api/v1/settings").json() == before, "an invalid patch changes nothing"


def test_a_patch_with_one_bad_value_applies_none_of_them(client: TestClient) -> None:
    response = client.patch("/api/v1/settings", json={"rerank_enabled": True, "storage_warn_pct": 5})
    assert_error(response, 422, "E_VALIDATION")
    assert client.get("/api/v1/settings").json()["rerank_enabled"] is False


def test_all_problems_in_a_patch_are_listed(client: TestClient) -> None:
    body = assert_error(
        client.patch("/api/v1/settings", json={"storage_warn_pct": 5, "near_duplicate_threshold": 7}), 422, "E_VALIDATION"
    )
    locs = {tuple(item["loc"]) for item in body["error"]["details"]["errors"]}
    assert locs == {("storage_warn_pct",), ("near_duplicate_threshold",)}


def test_the_error_message_names_the_field(client: TestClient) -> None:
    body = assert_error(client.patch("/api/v1/settings", json={"storage_warn_pct": 5}), 422, "E_VALIDATION")
    assert body["error"]["message"].startswith("storage_warn_pct:")


def test_a_body_that_is_not_json_is_rejected(client: TestClient) -> None:
    body = assert_error(client.patch("/api/v1/settings", content=b"{broken", headers=JSON), 422, "E_VALIDATION")
    assert "not valid JSON" in body["error"]["message"]
    assert_error(client.patch("/api/v1/settings", content=b"", headers=JSON), 422, "E_VALIDATION")


def test_turning_the_guard_off_and_on_takes_effect_for_the_api(client: TestClient, guard: OfflineGuard) -> None:
    client.patch("/api/v1/settings", json={"offline_guard_enabled": False})
    assert guard.enabled is False
    assert client.get("/api/v1/health").json()["offline_guard"]["enabled"] is False
    os.environ.pop("HF_HUB_OFFLINE", None)
    client.patch("/api/v1/settings", json={"offline_guard_enabled": True})
    assert guard.enabled is True and os.environ["HF_HUB_OFFLINE"] == "1"


def test_semantic_validators_can_be_registered_per_setting(client: TestClient) -> None:
    def reject(value: Any, state: Any) -> None:
        raise ValueError("The folder does not exist")

    settings_validation.register_setting_validator("watch_folder", reject)
    try:
        body = assert_error(client.patch("/api/v1/settings", json={"watch_folder": "C:\\nope"}), 422, "E_VALIDATION")
        assert body["error"]["details"]["errors"] == [{"loc": ["watch_folder"], "msg": "The folder does not exist"}]
        assert client.patch("/api/v1/settings", json={"voice_auto_send": True}).status_code == 200  # other keys unaffected
    finally:
        settings_validation.clear_setting_validators()


# JSON content type ----------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "headers",
    [
        {"content-type": "text/plain"},
        {"content-type": "application/x-www-form-urlencoded"},
        {"content-type": "multipart/form-data; boundary=x"},
        {"content-type": "application/jsonp"},
        {"content-type": "application/octet-stream"},
        {},  # no Content-Type at all
    ],
)
def test_json_endpoints_require_application_json(client: TestClient, headers: dict[str, str]) -> None:
    response = client.patch("/api/v1/settings", content=b'{"rerank_enabled": true}', headers=headers)
    body = assert_error(response, 415, "E_UNSUPPORTED_FILE")
    assert body["error"]["details"]["expected"] == "application/json"
    assert client.get("/api/v1/settings").json()["rerank_enabled"] is False


@pytest.mark.parametrize(
    "content_type", ["application/json", "Application/JSON", "application/json; charset=utf-8", " application/json ;charset=UTF-8"]
)
def test_application_json_in_any_spelling_is_accepted(client: TestClient, content_type: str) -> None:
    response = client.patch("/api/v1/settings", content=b'{"rerank_enabled": true}', headers={"content-type": content_type})
    assert response.status_code == 200


def test_requests_without_a_body_need_no_content_type(client: TestClient) -> None:
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/settings", headers={"content-type": "text/plain"}).status_code == 200


def test_every_json_router_gets_the_check() -> None:
    app = FastAPI()
    router = APIRouter(prefix="/x", route_class=JsonRoute)

    @router.post("/echo")
    async def echo() -> dict[str, bool]:
        return {"ran": True}

    app.include_router(router)
    from wele.api.errors import install_error_handlers

    install_error_handlers(app)
    with TestClient(app) as test_client:
        assert test_client.post("/x/echo", content=b"hello", headers={"content-type": "text/plain"}).status_code == 415
        assert test_client.post("/x/echo").json() == {"ran": True}  # no body, nothing to check
        assert test_client.post("/x/echo", json={}).status_code == 200


# Host and Origin ------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "host",
    ["evil.com", "evil.com:8000", "localhost", "localhost:9999", "127.0.0.1", "127.0.0.1.evil.com:8000",
     "localhost.evil.com:8000", "0.0.0.0:8000", "[::1]:8000", "192.168.1.20:8000", ""],
)
def test_a_foreign_host_header_is_rejected(client: TestClient, host: str) -> None:
    response = client.get("/api/v1/health", headers={"host": host})
    body = assert_error(response, 403, "E_FORBIDDEN")
    assert body["error"]["details"]["header"] == "Host"
    assert "services" not in response.text, "nothing of the real answer may leak"


@pytest.mark.parametrize("host", ["localhost:8000", "127.0.0.1:8000", "LOCALHOST:8000", "Localhost:8000"])
def test_the_two_local_hosts_are_accepted(client: TestClient, host: str) -> None:
    assert client.get("/api/v1/health", headers={"host": host}).status_code == 200


def test_the_host_check_covers_every_route_and_method(client: TestClient) -> None:
    for method, path in [("GET", "/api/v1/settings"), ("PATCH", "/api/v1/settings"), ("GET", "/nope"), ("DELETE", "/api/v1/models"),
                         ("GET", "/api/v1/openapi.json")]:
        response = client.request(method, path, headers={"host": "evil.com", **JSON}, content=b"{}" if method == "PATCH" else None)
        assert_error(response, 403, "E_FORBIDDEN")


def test_a_foreign_host_cannot_change_settings(client: TestClient) -> None:
    response = client.patch("/api/v1/settings", json={"rerank_enabled": True}, headers={"host": "evil.com"})
    assert response.status_code == 403
    assert client.get("/api/v1/settings").json()["rerank_enabled"] is False


@pytest.mark.parametrize(
    "origin",
    ["http://evil.com", "https://evil.com", "http://localhost:5173", "http://localhost", "https://localhost:8000",
     "http://127.0.0.1:8001", "null", "http://localhost.evil.com:8000", "file://", ""],
)
def test_a_foreign_origin_is_rejected(client: TestClient, origin: str) -> None:
    response = client.get("/api/v1/health", headers={"origin": origin})
    body = assert_error(response, 403, "E_FORBIDDEN")
    assert body["error"]["details"]["header"] == "Origin"


@pytest.mark.parametrize("origin", ["http://localhost:8000", "http://127.0.0.1:8000", "HTTP://LOCALHOST:8000"])
def test_the_apps_own_origin_is_accepted(client: TestClient, origin: str) -> None:
    response = client.patch("/api/v1/settings", json={"voice_auto_send": True}, headers={"origin": origin})
    assert response.status_code == 200
    assert not any(name.startswith("access-control-") for name in response.headers), "CORS stays off"


def test_a_foreign_origin_cannot_change_settings(client: TestClient) -> None:
    response = client.patch("/api/v1/settings", json={"voice_auto_send": True}, headers={"origin": "http://evil.com"})
    assert response.status_code == 403
    assert client.get("/api/v1/settings").json()["voice_auto_send"] is False


def test_a_cross_site_preflight_gets_no_cors_headers(client: TestClient) -> None:
    response = client.options(
        "/api/v1/settings",
        headers={"origin": "http://evil.com", "access-control-request-method": "PATCH"},
    )
    assert response.status_code == 403
    assert not any(name.startswith("access-control-") for name in response.headers)


def test_the_host_port_follows_the_configured_port(tmp_path) -> None:  # type: ignore[no-untyped-def]
    settings = load_settings(env_file=None, data_root=tmp_path / "ls", api_port=8765)
    with TestClient(create_app(settings, guard=OfflineGuard()), base_url="http://127.0.0.1:8765") as test_client:
        assert test_client.get("/api/v1/health").status_code == 200
        assert test_client.get("/api/v1/health", headers={"host": "127.0.0.1:8000"}).status_code == 403
        assert test_client.get("/api/v1/health", headers={"origin": "http://localhost:8765"}).status_code == 200


# Error envelope -------------------------------------------------------------------------------------------

def test_unknown_routes_answer_with_the_envelope(client: TestClient) -> None:
    body = assert_error(client.get("/api/v1/nothing"), 404, "E_NOT_FOUND")
    assert body["error"]["message"] == "Not found"
    assert_error(client.get("/docs"), 404, "E_NOT_FOUND")  # the CDN-backed docs page is switched off


def test_a_wrong_method_answers_with_the_envelope(client: TestClient) -> None:
    response = client.delete("/api/v1/settings")
    assert_error(response, 405, "E_VALIDATION")
    assert "allow" in response.headers  # which methods the path does accept


def test_request_validation_failures_are_e_validation(app: FastAPI) -> None:
    @app.get("/api/v1/_probe/{count}")
    def probe(count: int) -> dict[str, int]:  # pragma: no cover - only the validation matters
        return {"count": count}

    with TestClient(app, base_url=BASE) as test_client:
        response = test_client.get("/api/v1/_probe/abc")
        body = assert_error(response, 422, "E_VALIDATION")
        assert body["error"]["details"]["errors"][0]["loc"] == ["path", "count"]
        assert "abc" not in response.text.replace("_probe/abc", ""), "the bad input is not echoed back"
        assert test_client.get("/api/v1/_probe/7").json() == {"count": 7}


def test_an_unexpected_error_is_e_internal_without_details(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(state: Any) -> None:
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr("wele.api.routes.build_health", explode)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as test_client:
        response = test_client.get("/api/v1/health")
    body = assert_error(response, 500, "E_INTERNAL")
    assert "secret" not in response.text and "Traceback" not in response.text
    assert "api.log" in body["error"]["message"]


def test_the_status_of_every_listed_code_matches_the_contract() -> None:
    assert HTTP_STATUS == {
        "E_VALIDATION": 422, "E_NOT_FOUND": 404, "E_UNAUTHORIZED": 401, "E_FORBIDDEN": 403, "E_CONFLICT": 409, "E_NOT_READY": 409, "E_OFFSET_MISMATCH": 409,
        "E_UPLOAD_INCOMPLETE": 409, "E_UNSUPPORTED_FILE": 415, "E_PAYLOAD_TOO_LARGE": 413,
        "E_RANGE_NOT_SATISFIABLE": 416, "E_NO_SPEECH": 422, "E_DISK_FULL": 507, "E_SERVICE_UNAVAILABLE": 503,
        "E_INTERNAL": 500,
    }


def test_openapi_is_served_without_pulling_assets_from_a_cdn(client: TestClient) -> None:
    response = client.get("/api/v1/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert {"/api/v1/health", "/api/v1/models", "/api/v1/settings"} <= set(paths)
    assert "patch" in paths["/api/v1/settings"] and "get" in paths["/api/v1/settings"]


def test_create_app_prepares_an_empty_data_folder(tmp_path) -> None:  # type: ignore[no-untyped-def]
    settings = load_settings(env_file=None, data_root=tmp_path / "fresh" / "local-storage")
    assert not settings.data_root.exists()
    create_app(settings, guard=OfflineGuard())
    assert (settings.data_root / "db" / "wele.sqlite3").is_file()
    assert (settings.data_root / "logs").is_dir()
    assert os.environ.get("HF_HUB_OFFLINE") == "1"  # the guard sets its environment when the app starts


def test_responses_have_the_nullable_fields_the_contract_requires(client: TestClient) -> None:
    settings = client.get("/api/v1/settings").json()
    assert set(settings) == set(DEFAULT_SETTINGS), "no key may be missing or extra"
    assert "storage_budget_gb" in settings and settings["storage_budget_gb"] is None
