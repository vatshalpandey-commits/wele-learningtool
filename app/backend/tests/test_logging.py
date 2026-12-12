from __future__ import annotations

import datetime as dt
import logging
import os
from collections.abc import Iterator
from logging.handlers import TimedRotatingFileHandler

import pytest

from wele.logging_setup import KEEP_DAYS, DailyFileHandler, configure_logging, log_path, shutdown_logging
from wele.storage.paths import PathResolver


@pytest.fixture(autouse=True)
def restore_root_logger() -> Iterator[None]:
    root = logging.getLogger()
    level = root.level
    yield
    shutdown_logging()
    root.setLevel(level)


def file_handler() -> DailyFileHandler:
    return next(h for h in logging.getLogger().handlers if isinstance(h, DailyFileHandler))


def test_logs_go_to_the_process_log_file(storage: PathResolver) -> None:
    path = configure_logging(storage, "api", console=False)
    assert path == storage.data_root / "logs" / "api.log" == log_path(storage, "api")
    logging.getLogger("wele.api").info("hello from the API")
    logging.getLogger("uvicorn.error").warning("uvicorn lines land in the same file")
    for handler in logging.getLogger().handlers:
        handler.flush()
    text = path.read_text(encoding="utf-8")
    assert "INFO    wele.api: hello from the API" in text
    assert "WARNING uvicorn.error: uvicorn lines land in the same file" in text
    assert text.splitlines()[0][:4].isdigit() and "Z " in text.splitlines()[0]  # UTC timestamp


def test_each_process_has_its_own_file(storage: PathResolver) -> None:
    assert configure_logging(storage, "worker", console=False).name == "worker.log"


def test_logs_are_rotated_daily_and_kept_for_14_days(storage: PathResolver) -> None:
    configure_logging(storage, "api", console=False)
    handler = file_handler()
    assert isinstance(handler, TimedRotatingFileHandler)
    assert handler.when == "MIDNIGHT"
    assert handler.backupCount == KEEP_DAYS == 14
    assert handler.encoding == "utf-8"


def test_rollover_keeps_only_14_old_files(storage: PathResolver) -> None:
    path = configure_logging(storage, "api", console=False)
    today = dt.date.today()
    for days_ago in range(1, 21):  # 20 old days
        (path.parent / f"api.log.{(today - dt.timedelta(days=days_ago)).isoformat()}").write_text("old\n")
    (path.parent / "worker.log.2020-01-01").write_text("another process's log must stay")
    logging.getLogger("wele.api").info("today's line")
    file_handler().doRollover()
    rotated = sorted(p.name for p in path.parent.glob("api.log.*"))
    assert len(rotated) == 14
    assert rotated[0] > f"api.log.{(today - dt.timedelta(days=15)).isoformat()}"  # the oldest were removed
    assert (path.parent / "worker.log.2020-01-01").exists()
    logging.getLogger("wele.api").info("after rollover")
    file_handler().flush()
    assert "after rollover" in path.read_text(encoding="utf-8") and "today's line" not in path.read_text(encoding="utf-8")


def test_a_log_file_that_cannot_be_renamed_does_not_stop_logging(storage: PathResolver, monkeypatch: pytest.MonkeyPatch) -> None:
    """On Windows a log that another program has open cannot be renamed. Logging must carry on."""
    path = configure_logging(storage, "api", console=False)
    handler = file_handler()
    logging.getLogger("wele.api").info("before")

    def refuse(source: str, dest: str) -> None:
        raise PermissionError("The process cannot access the file because it is being used by another process")

    monkeypatch.setattr(handler, "rotate", refuse)
    handler.doRollover()  # must not raise
    logging.getLogger("wele.api").info("still logging")
    handler.flush()
    text = path.read_text(encoding="utf-8")
    assert "before" in text and "still logging" in text
    assert handler.rolloverAt > dt.datetime.now().timestamp()  # tries again later


def test_configuring_twice_does_not_duplicate_handlers(storage: PathResolver) -> None:
    configure_logging(storage, "api", console=False)
    configure_logging(storage, "api", console=False)
    assert sum(isinstance(h, DailyFileHandler) for h in logging.getLogger().handlers) == 1


def test_shutdown_releases_the_file(storage: PathResolver) -> None:
    path = configure_logging(storage, "api", console=False)
    logging.getLogger("wele.api").info("x")
    shutdown_logging()
    assert not any(isinstance(h, DailyFileHandler) for h in logging.getLogger().handlers)
    path.unlink()  # on Windows this fails while a handler still holds the file


def test_messages_in_indian_scripts_are_written_as_utf8(storage: PathResolver) -> None:
    path = configure_logging(storage, "api", console=False)
    logging.getLogger("wele.api").info("பாடம் 4 · व्याख्यान · പ്രഭാഷണം")
    file_handler().flush()
    assert "பாடம் 4 · व्याख्यान · പ്രഭാഷണം" in path.read_text(encoding="utf-8")


def test_the_console_gets_the_same_lines(storage: PathResolver, capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(storage, "api", console=True)
    logging.getLogger("wele.api").error("seen on the console")
    assert "seen on the console" in capsys.readouterr().err
    assert os.path.exists(log_path(storage, "api"))


def test_http_client_chatter_stays_out_of_the_log(storage: PathResolver) -> None:
    path = configure_logging(storage, "api", console=False)
    logging.getLogger("httpx").info('HTTP Request: GET http://127.0.0.1:6333/readyz "HTTP/1.1 200 OK"')
    logging.getLogger("httpx").warning("a real problem")
    file_handler().flush()
    text = path.read_text(encoding="utf-8")
    assert "readyz" not in text and "a real problem" in text
