"""The FastAPI app factory (AD-06: API, media and the built frontend share one origin)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from wele import __version__, auth
from wele.api import (
    auth_routes,
    frames_routes,
    library_routes,
    media,
    notes_routes,
    operations_routes,
    qa_routes,
    quiz_routes,
    storage_routes,
    transcript_routes,
    voice_routes,
)
from wele.api import events as events_routes
from wele.api import intakes as intakes_routes
from wele.api.background import Background
from wele.api.errors import install_error_handlers
from wele.api.frontend import mount_frontend
from wele.api.routes import router
from wele.api.security import LocalOnlyMiddleware, SecurityHeadersMiddleware, SessionMiddleware
from wele.api.settings_validation import register_setting_validator
from wele.api.state import ApiState
from wele.config import Settings, get_settings
from wele.offline_guard import OfflineGuard, current_guard, start_guard
from wele.storage.bootstrap import prepare_storage
from wele.storage.intakes import IntakeService
from wele.watch import check_watch_folder

log = logging.getLogger("wele.api")


def create_app(settings: Settings | None = None, *, guard: OfflineGuard | None = None, background: bool = False,
               frontend_dir: Path | None = None) -> FastAPI:
    """Build the app: prepare the data folder and database, start the offline guard and run its
    self-test, then wire the routes. ``wele-api`` calls this once at startup, with ``background=True`` so the
    watch folder and the sweepers run; tests leave them off. ``frontend_dir`` is the built frontend to serve from the
    same origin (``wele-api`` passes ``app/frontend/dist``); without one only the API and the media are served."""
    settings = settings or get_settings()
    report = prepare_storage(settings)  # data folders + pending migrations; idempotent
    if guard is None:
        try:
            guard = current_guard()
        except RuntimeError:  # started as `uvicorn --factory` instead of `wele-api`
            guard = start_guard(settings, db_path=report.resolver.db_path)
    guard.apply_environment()
    result = guard.self_test()  # I7: reported through /api/v1/health
    if not result.passed:
        log.error("Offline guard self-test failed: %s", result.summary())

    state = ApiState(settings=settings, resolver=report.resolver, guard=guard,
                     intakes=IntakeService(settings, report.resolver),
                     session_token=auth.load_or_create_token(auth.token_path(settings)))

    from wele.vectordb.upsert import register_delete_hook

    register_delete_hook(settings, guard, db_path=report.resolver.db_path)  # WF-08 section 1: points before files
    storage_routes.register_validators()
    operations_routes.register_validators()
    def watch_folder_ok(value: Any, st: ApiState) -> None:
        if value is not None:
            check_watch_folder(value, st.resolver)

    register_setting_validator("watch_folder", watch_folder_ok)
    worker_threads = Background(state) if background else None
    state.warm_models = background  # ADR-0034: tests do not load real models behind the test's back

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if worker_threads is not None:
            worker_threads.start()
            recovered = state.intakes.recover() if state.intakes is not None else 0  # uploads a stopped API left verifying
            if recovered:
                log.info("%d upload(s) that were being verified when the API stopped can be completed again", recovered)
            state.qa_service().recover()  # questions a stopped API left unanswered are failed
            state.setup_jobs().recover()  # model downloads a stopped API left running are failed (I21)
            state.setup_status().warm()  # the doctor checks take seconds: have the first-run answer ready (I21)
            state.warm_question_models()  # ADR-0034: the first question does not wait ~13 s for its models
        yield
        if worker_threads is not None:
            worker_threads.stop()
        state.close()

    app = FastAPI(
        title="WeLe",
        version=__version__,
        description="Localhost multilingual video understanding and QA. Contracts: specs/api/REST_API.md",
        # The interactive docs pages load assets from a CDN; the API never asks the browser to go online.
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/v1/openapi.json",
        lifespan=lifespan,
    )
    app.state.wele = state
    install_error_handlers(app)
    app.include_router(router)
    app.include_router(intakes_routes.json_router)
    app.include_router(intakes_routes.upload_router)
    app.include_router(library_routes.router)
    app.include_router(transcript_routes.router)
    app.include_router(frames_routes.router)
    app.include_router(qa_routes.router)
    app.include_router(quiz_routes.router)
    app.include_router(notes_routes.router)  # ADR-0025
    app.include_router(voice_routes.router)
    app.include_router(events_routes.router)
    app.include_router(storage_routes.router)
    app.include_router(storage_routes.media_router)
    app.include_router(operations_routes.router)
    app.include_router(operations_routes.media_router)
    app.include_router(media.router)
    app.include_router(auth_routes.router)
    if frontend_dir is not None:
        mount_frontend(app, frontend_dir)  # after every route: it answers whatever is left (the SPA fallback)
    # Added innermost first: a request meets the headers wrapper, then Host and Origin, then the session token.
    app.add_middleware(SessionMiddleware, token=state.session_token)
    app.add_middleware(LocalOnlyMiddleware, port=settings.api_port)
    app.add_middleware(SecurityHeadersMiddleware)
    return app
