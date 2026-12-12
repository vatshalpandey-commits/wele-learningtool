"""What every entry point (``wele-api``, ``wele-worker``, ``wele``) does first.

The order matters: the configuration is validated, then the offline guard sets its environment
variables, and only then may anything import an ML library. Then the data folder, the database and
the log file are made ready.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import NoReturn

from wele.config import ConfigError, Settings, load_settings
from wele.logging_setup import configure_logging
from wele.offline_guard import OfflineGuard, start_guard
from wele.storage.bootstrap import StorageReport, prepare_storage
from wele.storage.paths import PathError

EXIT_CONFIG = 2


def die(message: str, code: int = EXIT_CONFIG) -> NoReturn:
    print(message, file=sys.stderr)
    raise SystemExit(code)


def load_settings_or_exit() -> Settings:
    """Settings, or a clear message and exit code 2 (fail fast on any invalid value)."""
    try:
        return load_settings()
    except ConfigError as error:
        die(str(error))


def start_process(process: str, *, console: bool = True) -> tuple[Settings, OfflineGuard, StorageReport]:
    """Validate the configuration, start the offline guard, prepare storage, start logging."""
    settings = load_settings_or_exit()
    guard = start_guard(settings)  # sets HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE before any ML import
    try:
        report = prepare_storage(settings)
    except PathError as error:
        die(f"Cannot use the data folder: {error}")
    except OSError as error:
        die(f"Cannot prepare the data folder {settings.data_root}: {error}")
    configure_logging(report.resolver, process, console=console)
    return settings, guard, report


def run_guarded(main: Callable[[], None]) -> None:
    """Run an entry point; Ctrl+C is a normal way to stop a server."""
    try:
        main()
    except KeyboardInterrupt:
        pass
