"""``wele-worker``: starts the worker and stops it gracefully on Ctrl+C or Ctrl+Break (at the next boundary)."""

from __future__ import annotations

import logging
import signal
import sys
from collections.abc import Callable
from types import FrameType

from wele.bootstrap import run_guarded, start_process


def _install_signal_handlers(request_stop: Callable[[], None]) -> None:
    log = logging.getLogger("wele.worker")

    def handler(signum: int, _frame: FrameType | None) -> None:
        log.info("Received %s: stopping at the next batch boundary", signal.Signals(signum).name)
        request_stop()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):  # SIGBREAK exists on Windows only
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, handler)


def _run() -> None:
    settings, guard, report = start_process("worker")
    from wele.worker.builtin import register_builtin
    from wele.worker.runner import Worker
    from wele.worker.stages import DEFAULT_REGISTRY

    register_builtin(DEFAULT_REGISTRY)
    from wele.asr.stages import register_speech

    register_speech(DEFAULT_REGISTRY)
    from wele.vision.stages import register_visual

    register_visual(DEFAULT_REGISTRY)
    from wele.vectordb.register import register_indexing

    register_indexing(DEFAULT_REGISTRY)
    from wele.qa.chapters import register_chaptering

    register_chaptering(DEFAULT_REGISTRY)
    from wele.multilingual.transcript_translation import register_translation

    register_translation(DEFAULT_REGISTRY)
    from wele.storage.maintenance import register_maintenance

    register_maintenance(DEFAULT_REGISTRY)
    from wele.operations.backup_jobs import register_backup

    register_backup(DEFAULT_REGISTRY)
    worker = Worker(settings, report.resolver, guard=guard)
    _install_signal_handlers(worker.request_stop)
    worker.startup()
    worker.run()


def main() -> None:
    run_guarded(_run)
    sys.exit(0)


if __name__ == "__main__":
    main()
