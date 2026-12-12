"""System and settings routes (REST_API "System and settings"): health, models, settings."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from wele.api.body import check, read_json
from wele.api.errors import ApiError, validation_details
from wele.api.health import build_health
from wele.api.security import JsonRoute
from wele.api.settings_validation import run_setting_validators
from wele.api.state import ApiState, get_state
from wele.contracts import api
from wele.storage import app_settings

router = APIRouter(prefix="/api/v1", route_class=JsonRoute)


@router.get("/health", response_model=api.Health, tags=["system"])
def health(request: Request) -> api.Health:
    """Service states, the offline guard (I7) and free disk."""
    return build_health(get_state(request))


@router.get("/models", response_model=list[api.ModelInfo], tags=["system"])
def list_models(request: Request) -> list[api.ModelInfo]:
    """The model registry (I5): which model and revision each stage uses."""
    with get_state(request).db() as conn:
        rows = conn.execute(
            "SELECT model_key, role, provider, model_id, revision, precision, active FROM models ORDER BY rowid"
        ).fetchall()
    from wele.registry import REGISTRY

    order = {spec.model_key: i for i, spec in enumerate(REGISTRY)}  # registry order; later additions are not last
    rows = sorted(rows, key=lambda row: order.get(row["model_key"], len(order)))
    return [api.ModelInfo(**{**dict(row), "active": bool(row["active"])}) for row in rows]


@router.get("/settings", response_model=api.Settings, tags=["settings"])
def get_settings(request: Request) -> api.Settings:
    with get_state(request).db() as conn:
        return api.Settings(**app_settings.get_all(conn))


@router.patch("/settings", response_model=api.Settings, tags=["settings"])
async def patch_settings(request: Request) -> api.Settings:
    """Change one or more settings. The body is checked against ``SettingsPatch`` in api.schema.json."""
    body = await read_json(request)
    return await run_in_threadpool(_apply_patch, get_state(request), body)


def _apply_patch(state: ApiState, body: Any) -> api.Settings:
    check("SettingsPatch", body)
    found = run_setting_validators(body, state)
    if found:
        first = found[0]
        where = ".".join(first["loc"]) or "body"
        raise ApiError("E_VALIDATION", f"{where}: {first['msg']}", details=validation_details(found))
    with state.db() as conn:
        app_settings.set_values(conn, body)
        values = app_settings.get_all(conn)
    if "offline_guard_enabled" in body:
        # HTTP clients obey this at once; model libraries pick it up at the next start.
        state.guard.enabled = bool(body["offline_guard_enabled"])
        if state.guard.enabled:
            state.guard.apply_environment()
    return api.Settings(**values)
