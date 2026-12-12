"""``wele library recover`` (WF-08 section 3, I5): rebuild SQLite from the artifacts on disk.

1. The current database is backed up (``wele.sqlite3.bak-<UTC>``) and emptied, except the settings and the model
   registry; missing tables are created by the migrations.
2. For each ``artifacts/<video_id>/manifest.json``: the ``videos`` row comes back from the manifest's snapshot and the
   ``probe`` artifact; every artifact file in the video's folder is re-hashed and registered (the manifest's
   ``current`` entries are current, the others superseded). A file whose hash differs from the manifest is skipped.
3. Model revisions are taken from each artifact's ``producer.model_ref``.
4. A video is ``ready`` if its ``records`` artifact is current and Qdrant holds exactly its points; otherwise it is
   ``queued`` with an ``ingest`` job, which reuses every artifact that is still valid and runs the rest.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import uuid
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver
from wele.timeutil import utc_now_iso

log = logging.getLogger("wele.storage")

COUNTED = {"asr_segments": ("segment_count", "segments"), "frames": ("frame_count", "frames"), "records": ("record_count", "records")}


@dataclass
class RecoverReport:
    backup: Path | None = None
    videos: list[tuple[str, str]] = field(default_factory=list)  # (video_id, status)
    artifacts: int = 0
    skipped: list[str] = field(default_factory=list)  # problems, one line each


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


KEEP_TABLES = ("schema_migrations", "app_settings", "models")  # the user's settings and the model registry survive


def _backup_and_empty(db_path: Path) -> Path | None:
    """Copy the database to ``<name>.bak-<UTC>`` (SQLite's online backup, so open connections are fine), then empty
    every table except :data:`KEEP_TABLES`."""
    if not db_path.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = db_path.with_name(f"{db_path.name}.bak-{stamp}")
    with closing(connect(db_path)) as conn:
        with closing(sqlite3.connect(str(backup))) as target:
            conn.backup(target)
        tables = [r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
        conn.execute("PRAGMA foreign_keys = OFF")
        with transaction(conn):
            for table in tables:
                if table not in KEEP_TABLES:
                    conn.execute(f'DELETE FROM "{table}"')
        conn.execute("PRAGMA foreign_keys = ON")
    return backup


def recover_library(settings: Any, resolver: PathResolver, *, qdrant_counts: Callable[[str], int | None],
                    echo: Callable[[str], None] = lambda _: None) -> RecoverReport:
    """``qdrant_counts(video_id)`` -> the video's points in Qdrant, or None when Qdrant is not reachable."""
    from wele.storage.bootstrap import prepare_storage

    report = RecoverReport(backup=_backup_and_empty(resolver.db_path))
    if report.backup:
        echo(f"The old database was backed up to {report.backup}")
    prepare_storage(settings)
    root = resolver.physical("local-storage/artifacts")
    manifests = sorted(root.glob("*/manifest.json")) if root.is_dir() else []
    revisions: dict[str, str] = {}
    for manifest_path in manifests:
        try:
            status = _recover_video(resolver, manifest_path, report, revisions, qdrant_counts)
        except Exception as error:  # one broken folder must not stop the rest
            log.exception("Recovering %s failed", manifest_path)
            report.skipped.append(f"{manifest_path.parent.name}: {type(error).__name__}: {error}")
            continue
        if status is not None:
            report.videos.append((manifest_path.parent.name, status))
            echo(f"  {manifest_path.parent.name}: {status}")
    with closing(connect(resolver.db_path)) as conn, transaction(conn):
        for key, revision in revisions.items():
            conn.execute("UPDATE models SET revision = ? WHERE model_key = ? AND revision = 'unresolved'", (revision, key))
    return report


def _recover_video(resolver: PathResolver, manifest_path: Path, report: RecoverReport, revisions: dict[str, str],
                   qdrant_counts: Callable[[str], int | None]) -> str | None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    video_id = manifest["video_id"]
    snap = manifest["data"]["video"]
    current = {entry["artifact_id"]: entry for entry in manifest["data"]["current"].values()}
    source = resolver.physical(snap["original_path"])
    if source.is_file() and _sha256(source) != snap["sha256"]:
        report.skipped.append(f"{video_id}: the original file does not match the manifest's SHA-256; video skipped")
        return None
    envelopes: list[tuple[dict[str, Any], str, str, int]] = []
    for path in sorted(manifest_path.parent.glob("*/*.json")):
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report.skipped.append(f"{video_id}: {path.name} is not readable JSON")
            continue
        digest = _sha256(path)
        expected = current.get(envelope.get("artifact_id"))
        if expected is not None and expected["sha256"] != digest:
            report.skipped.append(f"{video_id}: {path.name} does not match its manifest hash; not registered")
            continue
        envelopes.append((envelope, resolver.logical(path), digest, path.stat().st_size))
    is_current = {e["artifact_id"] for e, *_ in envelopes if e["artifact_id"] in current}
    probe = next((e["data"] for e, *_ in envelopes if e["artifact_type"] == "probe" and e["artifact_id"] in is_current), None)
    now = utc_now_iso()
    with closing(connect(resolver.db_path)) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO videos (video_id, sha256, source_type, original_filename, title, source_url, youtube_id, size_bytes,"
            " original_path, playback_path, audio_path, poster_path, status, progress, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0, ?, ?)",
            (video_id, snap["sha256"], snap["source_type"], snap["original_filename"], snap["title"], snap.get("source_url"),
             snap.get("youtube_id"), snap["size_bytes"], snap["original_path"], snap.get("playback_path"), snap.get("audio_path"),
             snap.get("poster_path"), snap["registered_at"], now))
        if probe is not None:
            conn.execute(
                "UPDATE videos SET duration_s = ?, container = ?, video_codec = ?, audio_codec = ?, width = ?, height = ?, fps = ?,"
                " has_audio = ?, playback_strategy = ? WHERE video_id = ?",
                (probe["duration_s"], probe["container"], probe["video"]["codec"], (probe["audio"] or {}).get("codec"),
                 probe["video"]["width"], probe["video"]["height"], probe["video"]["fps"], 1 if probe["audio"] else 0,
                 probe["playback_strategy"], video_id))
        for envelope, logical, digest, size in sorted(envelopes, key=lambda e: e[0]["created_at"]):
            producer = envelope["producer"]
            conn.execute(
                "INSERT INTO stage_artifacts (artifact_id, video_id, artifact_type, variant, path, sha256, size_bytes,"
                " schema_version, model_ref, params_hash, inputs, is_current, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (envelope["artifact_id"], video_id, envelope["artifact_type"], envelope["variant"], logical, digest, size,
                 envelope["schema_version"], producer["model_ref"], producer["params_hash"], json.dumps(envelope["inputs"]),
                 1 if envelope["artifact_id"] in is_current else 0, envelope["created_at"]))
            report.artifacts += 1
            ref = producer.get("model_ref")
            if ref and "@" in ref:
                key, revision = ref.split("@", 1)
                revisions.setdefault(key, revision)
            if envelope["artifact_id"] in is_current and envelope["artifact_type"] in COUNTED:
                column, field_name = COUNTED[envelope["artifact_type"]]
                conn.execute(f"UPDATE videos SET {column} = ? WHERE video_id = ?", (len(envelope["data"][field_name]), video_id))
            if envelope["artifact_id"] in is_current and envelope["artifact_type"] == "vad_lid":
                shares = envelope["data"]["language_shares"]
                if shares:
                    primary = max(shares, key=lambda k: shares[k])
                    conn.execute("UPDATE videos SET primary_language = ?, language_shares = ? WHERE video_id = ?",
                                 (primary, json.dumps(shares), video_id))
        records = next((e for e, *_ in envelopes if e["artifact_type"] == "records" and e["artifact_id"] in is_current), None)
        stored = qdrant_counts(video_id) if records is not None else None
        if records is not None and stored == len(records["data"]["records"]):
            conn.execute("UPDATE videos SET status = 'ready', progress = 1.0, ready_at = ?, pipeline_version = ? WHERE video_id = ?",
                         (now, records["producer"]["pipeline_version"], video_id))
            return "ready"
        conn.execute("INSERT INTO jobs (job_id, job_type, video_id, status, params, created_at) VALUES (?, 'ingest', ?, 'queued', '{}', ?)",
                     (str(uuid.uuid4()), video_id, now))
        return "queued"
