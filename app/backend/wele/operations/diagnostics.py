"""Diagnostics bundle (I23): ``POST /api/v1/diagnostics`` and ``wele diagnostics`` build
``local-storage/diagnostics/<id>.zip``, served at ``/media/diagnostics/{id}`` and deleted after 7 days.

Included: the last 7 days of logs, the ``wele doctor`` results, versions, settings, the model registry, a GPU
snapshot, ``job_stages`` telemetry, ``job_events`` (the data of ``qa_*`` events removed) and ``network_events``.

Never included: media, transcripts, OCR text, descriptions, questions, answers, video titles, filenames, URLs or
tokens. Everything written into the zip goes through :class:`Scrubber`, which replaces every known title, filename,
source URL, question and answer with the ID it belongs to, the user's profile folder in paths with ``<home>``, and
blanks anything shaped like a Hugging Face token.
Job params are left out (they can hold a YouTube URL), and so are the artifact files and the QA tables.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import platform
import re
import sqlite3
import sys
import time
import uuid
import zipfile
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from wele import __version__
from wele.config import Settings
from wele.storage import app_settings
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.timeutil import to_iso, utc_now

log = logging.getLogger("wele.diagnostics")

KEEP_DAYS = 7
LOG_DAYS = 7
FOLDER = "local-storage/diagnostics"
TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{8,}\b")
SECRETISH_RE = re.compile(r"(?i)((?:token|authorization|password|secret)[\"']?\s*[:=]\s*[\"']?)([^\s\"',}]+)")
PACKAGES = ("torch", "ctranslate2", "faster-whisper", "transformers", "huggingface-hub", "onnxruntime-gpu", "surya-ocr",
            "fastapi", "uvicorn", "pydantic", "httpx", "numpy", "opencv-python-headless", "pytesseract", "silero-vad")
QA_EVENT_PREFIX = "qa_"
# ADR-0023: shorter strings ("error", "C++") are too likely to be ordinary log words; replacing them everywhere made
# the logs unreadable. Questions and answers are never in the bundle at all.
MIN_PRIVATE_CHARS = 8


def logical_path(diagnostics_id: str) -> str:
    return f"{FOLDER}/{diagnostics_id}.zip"


def is_expired(path: Path, now: float | None = None) -> bool:
    return (now or time.time()) - path.stat().st_mtime > KEEP_DAYS * 86400


def delete_expired(resolver: PathResolver, now: float | None = None) -> int:
    folder = resolver.physical(FOLDER)
    removed = 0
    if folder.is_dir():
        for path in folder.glob("*.zip"):
            try:
                if is_expired(path, now):
                    path.unlink()
                    removed += 1
            except OSError:
                pass
        for part in folder.glob("*.part"):
            if (now or time.time()) - part.stat().st_mtime > 3600:
                part.unlink(missing_ok=True)
    return removed


@dataclass(frozen=True)
class DiagnosticsResult:
    diagnostics_id: str
    path: Path
    size_bytes: int
    created_at: datetime

    def as_api(self) -> dict[str, Any]:
        return {
            "diagnostics_id": self.diagnostics_id,
            "download_url": f"/media/diagnostics/{self.diagnostics_id}",
            "size_bytes": self.size_bytes,
            "created_at": to_iso(self.created_at),
            "expires_at": to_iso(self.created_at + timedelta(days=KEEP_DAYS)),
        }


# Privacy --------------------------------------------------------------------------------------------------------

class Scrubber:
    """Replaces private strings with IDs, and the user's profile folder in paths with ``<home>``.

    One compiled alternation, longest string first, scans each document once: a title is never half-replaced by a
    shorter one, and a replacement is never matched again (before, a title such as "video" also rewrote the
    ``<video:...>`` labels already written, and every private string cost one more pass over every log)."""

    def __init__(self, replacements: dict[str, str], *, home: Path | None = None) -> None:
        table: dict[str, str] = {}
        for text, label in replacements.items():
            if text and len(text.strip()) >= MIN_PRIVATE_CHARS:
                # also the forms the text takes inside JSON and in log lines
                for form in (text, json.dumps(text, ensure_ascii=False)[1:-1], json.dumps(text)[1:-1]):
                    table.setdefault(form, label)
        self._table = table
        longest_first = sorted(table, key=len, reverse=True)
        self._pattern = re.compile("|".join(re.escape(t) for t in longest_first)) if longest_first else None
        # The profile folder (C:\Users\<name>) is in every absolute path of the settings and the logs: plain,
        # JSON-escaped and with forward slashes, in any letter case.
        folder = str(home if home is not None else Path.home())
        forms = {folder, folder.replace("\\", "\\\\"), folder.replace("\\", "/")} if len(folder) > 3 else set()
        self._home = (re.compile("|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True)), re.IGNORECASE)
                      if forms else None)

    @classmethod
    def from_db(cls, conn: sqlite3.Connection) -> Scrubber:
        found: dict[str, str] = {}
        for row in conn.execute("SELECT video_id, title, original_filename, source_url FROM videos"):
            label = f"<video:{row['video_id']}>"
            for value in (row["title"], row["original_filename"], row["source_url"]):
                if value:
                    found[str(value)] = label
                    stem = Path(str(value)).stem
                    if stem and stem != value:
                        found[stem] = label
        for row in conn.execute("SELECT intake_id, original_filename, source_url FROM intakes"):
            for value in (row["original_filename"], row["source_url"]):
                if value:
                    found[str(value)] = f"<intake:{row['intake_id']}>"
        for row in conn.execute("SELECT turn_id, question_text, question_normalized, answer_text FROM qa_turns"):
            for value in (row["question_text"], row["question_normalized"], row["answer_text"]):
                if value:
                    found[str(value)] = f"<qa_turn:{row['turn_id']}>"
        return cls(found)

    def __call__(self, text: str) -> str:
        if self._pattern is not None:
            text = self._pattern.sub(lambda match: self._table[match.group(0)], text)
        if self._home is not None:
            text = self._home.sub("<home>", text)
        text = TOKEN_RE.sub("hf_***", text)
        return SECRETISH_RE.sub(lambda m: m.group(1) + "***", text)


# Collecting -----------------------------------------------------------------------------------------------------

def _rows(conn: sqlite3.Connection, query: str, *params: Any) -> list[dict[str, Any]]:
    return [dict(row) for row in conn.execute(query, params)]


def _versions() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"wele": __version__, "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(), "packages": packages}


def _gpu() -> dict[str, Any] | None:
    try:
        from wele.system import read_gpu_info

        info = read_gpu_info(use_cache=False)
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"}
    if info is None:
        return None
    data = info.__dict__ if hasattr(info, "__dict__") else dict(info)  # type: ignore[call-overload]
    try:
        from wele.worker.telemetry import NvmlSampler

        sample = NvmlSampler().sample()
        if sample is not None:
            data = {**data, "sample": getattr(sample, "__dict__", str(sample))}
    except Exception:  # noqa: BLE001  (the static info is enough)
        pass
    return json.loads(json.dumps(data, default=str))


def _doctor(settings: Settings) -> dict[str, Any]:
    try:
        from wele.doctor import run_checks, run_model_checks

        checks = run_checks(settings)
        models = run_model_checks(settings, checks)
        return {"checks": [c.as_dict() for c in checks], "models": [m.as_dict() for m in models]}
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"}


def _env_settings(settings: Settings) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in settings.model_dump().items():
        if any(word in key.lower() for word in ("token", "secret", "password")):
            continue
        out[key] = str(value) if isinstance(value, Path) else value
    return json.loads(json.dumps(out, default=str))


def _log_files(resolver: PathResolver, since: float) -> list[Path]:
    folder = resolver.physical("local-storage/logs")
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.stat().st_mtime >= since)


def _events(conn: sqlite3.Connection, since: str) -> list[dict[str, Any]]:
    events = _rows(conn, "SELECT event_id, job_id, video_id, intake_id, turn_id, stage, level, event_type, message, data, created_at"
                         " FROM job_events WHERE created_at >= ? ORDER BY event_id", since)
    for event in events:
        if str(event["event_type"]).startswith(QA_EVENT_PREFIX):
            event["data"] = None  # questions and answers travel in qa_* data
            event["message"] = event["event_type"]
        else:
            try:
                event["data"] = json.loads(event["data"]) if event["data"] else None
            except ValueError:
                event["data"] = None
    return events


def collect(settings: Settings, resolver: PathResolver, *, now: datetime | None = None,
            doctor: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[Path], Scrubber]:
    """What goes into the bundle: (JSON documents by file name, log files, the scrubber)."""
    moment = now or utc_now()
    since_iso = to_iso(moment - timedelta(days=LOG_DAYS))
    with closing(connect(resolver.db_path)) as conn:
        scrubber = Scrubber.from_db(conn)
        documents: dict[str, Any] = {
            "settings.json": {"app_settings": app_settings.get_all(conn), "environment": _env_settings(settings)},
            "models.json": _rows(conn, "SELECT * FROM models ORDER BY rowid"),
            "index_versions.json": _rows(conn, "SELECT * FROM index_versions ORDER BY index_version"),
            "jobs.json": _rows(conn, "SELECT job_id, job_type, video_id, status, priority, from_stage, current_stage, attempt,"
                                     " max_auto_attempts, error_code, error_message, created_at, started_at, finished_at FROM jobs"
                                     " WHERE created_at >= ? ORDER BY created_at", since_iso),
            "job_stages.json": _rows(conn, "SELECT s.stage_run_id, s.job_id, s.video_id, s.stage, s.attempt, s.status, s.items_total,"
                                           " s.items_done, s.model_ref, s.started_at, s.finished_at, s.duration_ms, s.lease_wait_ms,"
                                           " s.peak_vram_mb, s.gpu_temp_max_c, s.gpu_throttled, s.throttle_reasons, s.error_code,"
                                           " s.error_message FROM job_stages s JOIN jobs j ON j.job_id = s.job_id"
                                           " WHERE j.created_at >= ? ORDER BY s.started_at", since_iso),
            "job_events.json": _events(conn, since_iso),
            "network_events.json": _rows(conn, "SELECT * FROM network_events WHERE created_at >= ? ORDER BY event_id", since_iso),
            "backup_runs.json": _rows(conn, "SELECT run_id, job_id, status, set_name, files_total, bytes_new, bytes_total, error_code,"
                                            " started_at, finished_at FROM backup_runs ORDER BY started_at DESC LIMIT 30"),
            "library.json": {
                "videos_by_status": _rows(conn, "SELECT status, COUNT(*) AS n FROM videos GROUP BY status"),
                "videos": _rows(conn, "SELECT video_id, status, source_type, duration_s, primary_language, size_bytes,"
                                      " last_error_code FROM videos ORDER BY created_at"),
                "schema_version": conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0],
            },
        }
    documents["doctor.json"] = doctor if doctor is not None else _doctor(settings)
    documents["versions.json"] = _versions()
    documents["gpu.json"] = _gpu()
    logs = _log_files(resolver, time.time() - LOG_DAYS * 86400)
    return documents, logs, scrubber


README = """WeLe diagnostics bundle ({id}), created {created}.

Included: logs from the last {days} days, wele doctor results, versions, settings, the model registry, a GPU
snapshot, job and stage telemetry, job events (question and answer data removed) and network events.

Never included: videos, audio, frames, transcripts, slide text, descriptions, questions, answers, video titles,
filenames, URLs or tokens. Titles, filenames and URLs are replaced by the ID they belong to, like <video:...>,
and your Windows user folder in file paths by <home>. Titles and filenames shorter than 8 characters are left as
they are, so that ordinary words in the logs stay readable.
"""


def build_bundle(settings: Settings, resolver: PathResolver, *, guard: Any = None, now: datetime | None = None,
                 doctor: dict[str, Any] | None = None) -> DiagnosticsResult:
    """Write ``local-storage/diagnostics/<id>.zip`` and return where it is. Deletes expired bundles first."""
    delete_expired(resolver)
    moment = now or utc_now()
    diagnostics_id = str(uuid.uuid4())
    documents, logs, scrub = collect(settings, resolver, now=moment, doctor=doctor)
    target = resolver.physical(logical_path(diagnostics_id))
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.txt", README.format(id=diagnostics_id, created=to_iso(moment), days=LOG_DAYS))
        for name, document in documents.items():
            zf.writestr(name, scrub(json.dumps(document, indent=1, ensure_ascii=False, default=str)))
        for path in logs:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError as error:
                text = f"(could not read {path.name}: {error})"
            zf.writestr(f"logs/{path.name}", scrub(text))
    os.replace(part, target)
    size = target.stat().st_size
    log.info("Diagnostics bundle %s written (%d bytes, %d log files)", diagnostics_id, size, len(logs))
    return DiagnosticsResult(diagnostics_id, target, size, moment.replace(tzinfo=moment.tzinfo or timezone.utc))
