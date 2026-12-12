"""``wele-api``: Uvicorn on 127.0.0.1 (never on another interface) and the port from ``WELE_API_PORT``."""

from __future__ import annotations

import logging

from wele import __version__
from wele.bootstrap import run_guarded, start_process

BIND_HOST = "127.0.0.1"  # the API is local-only (AD-01, R20); this is deliberately not configurable


def _serve() -> None:
    settings, guard, report = start_process("api")
    import uvicorn

    from wele.api.app import create_app
    from wele.api.frontend import default_frontend_dir

    log = logging.getLogger("wele.api")
    frontend = default_frontend_dir()
    app = create_app(settings, guard=guard, background=True, frontend_dir=frontend)
    if not (frontend / "index.html").is_file():
        log.warning("No built frontend in %s: run `npm run build` in app/frontend (or `npm run dev` on port 5173)", frontend)
    log.info(
        "WeLe API %s on http://%s:%d (data root %s, schema version %d, offline guard %s)",
        __version__, BIND_HOST, settings.api_port, settings.data_root, report.schema_version,
        "on" if guard.enabled else "OFF",
    )
    # log_config=None: Uvicorn's loggers propagate to the root logger, which writes logs/api.log.
    # Uvicorn shuts down gracefully on Ctrl+Break (how the launcher stops the API), then raises the signal again with the
    # handler that was there before. Windows' default for SIGBREAK ends the process with exit code 3; this handler turns
    # it into KeyboardInterrupt, which Uvicorn and run_guarded treat as a normal stop (exit code 0).
    _break_is_a_normal_stop()
    # timeout_graceful_shutdown: open event streams (SSE) never end by themselves, so without a limit Uvicorn would wait for
    # them forever on Ctrl+C / Ctrl+Break and the launcher could not stop the API cleanly (I21).
    uvicorn.run(app, host=BIND_HOST, port=settings.api_port, log_config=None, access_log=True, timeout_graceful_shutdown=5)


def _break_is_a_normal_stop() -> None:
    import signal

    number = getattr(signal, "SIGBREAK", None)  # Windows only
    if number is None:
        return

    def stop(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(number, stop)


def main() -> None:
    run_guarded(_serve)


if __name__ == "__main__":
    main()
