"""``wele-launcher``: the one-click tray app (I21). One instance per user; a second one exits (and opens WeLe
in the browser if it is running). Logs go to ``local-storage/logs/launcher.log``."""

from __future__ import annotations

import logging
import sys
import webbrowser

from wele.bootstrap import load_settings_or_exit
from wele.launcher.windows import SingleInstance, ensure_hidden_console

EXIT_ALREADY_RUNNING = 0


def main() -> int:
    instance = SingleInstance()
    settings = load_settings_or_exit()
    from wele.logging_setup import configure_logging
    from wele.storage.paths import PathResolver

    resolver = PathResolver.from_settings(settings)
    configure_logging(resolver, "launcher", console=sys.stderr is not None and sys.stderr.isatty())
    log = logging.getLogger("wele.launcher")
    if not instance.acquire():
        log.info("Another WeLe launcher is already running; this one exits")
        from wele import auth
        from wele.launcher.services import http_probes

        token_file = auth.token_path(settings)
        if http_probes(settings.qdrant_url, settings.ollama_url, settings.api_port, lambda: auth.read_token(token_file)).api_healthy():
            webbrowser.open(auth.browser_url(settings.api_port, auth.read_token(token_file)))
        return EXIT_ALREADY_RUNNING
    try:
        ensure_hidden_console()
        from wele import auth
        from wele.launcher.services import Stack, StackConfig, SubprocessRunner, http_probes
        from wele.launcher.tray import Tray

        token_file = auth.token_path(settings)
        auth.load_or_create_token(token_file)  # before the API starts, so the launcher and the API hold the same one
        config = StackConfig(qdrant_exe=settings.qdrant_exe, api_port=settings.api_port,
                             logs_dir=resolver.physical("local-storage/logs"), token_file=token_file)
        stack = Stack(config, SubprocessRunner(),
                      http_probes(settings.qdrant_url, settings.ollama_url, settings.api_port, lambda: auth.read_token(token_file)))
        log.info("WeLe launcher started (Qdrant %s, API port %d)", settings.qdrant_exe, settings.api_port)
        Tray(stack).run()
        log.info("WeLe launcher quit")
        return 0
    finally:
        instance.release()


def run() -> None:
    sys.exit(main())


if __name__ == "__main__":
    run()
