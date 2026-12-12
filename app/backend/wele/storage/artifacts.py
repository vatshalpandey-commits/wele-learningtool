"""The artifact writer (I5, STAGE_ARTIFACTS).

Every stage that produces data writes one JSON artifact:

1. build the envelope, validate it against ``stage_artifacts.schema.json`` (I6);
2. write it into ``tmp/`` and rename it into place (``artifacts/<video_id>/<type>/<utc>_<id8>.json``);
3. register it in ``stage_artifacts``: mark it current and supersede the previous one of the same
   (video, type, variant), and mark everything built from the superseded artifact stale;
4. refresh ``artifacts/<video_id>/manifest.json`` (validated too): the video snapshot plus the current
   artifact per type, enough to rebuild the library if SQLite is lost.

Artifacts never contain secrets or absolute paths.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from wele import PIPELINE_VERSION
from wele.contracts.validate import validate
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver
from wele.timeutil import from_iso, utc_now_iso

log = logging.getLogger("wele.artifacts")


@dataclass(frozen=True)
class ArtifactInfo:
    artifact_id: str
    video_id: str
    artifact_type: str
    variant: str
    path: str  # logical
    sha256: str
    size_bytes: int
    model_ref: str | None
    params_hash: str
    created_at: str


def params_hash(params: Mapping[str, Any] | None) -> str:
    """SHA-256 of the canonical JSON of the parameters that affect the output."""
    canonical = json.dumps(params or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def manifest_key(artifact_type: str, variant: str) -> str:
    """``chapters:hi`` and ``transcript_translation:ta`` in the manifest; plain names otherwise."""
    return f"{artifact_type}:{variant}" if variant else artifact_type


def _info(row: sqlite3.Row) -> ArtifactInfo:
    return ArtifactInfo(row["artifact_id"], row["video_id"], row["artifact_type"], row["variant"], row["path"],
                        row["sha256"], row["size_bytes"] or 0, row["model_ref"], row["params_hash"], row["created_at"])


class ArtifactStore:
    def __init__(self, resolver: PathResolver) -> None:
        self.resolver = resolver

    # Reading --------------------------------------------------------------------------------------------
    def current(self, video_id: str, artifact_type: str, variant: str = "") -> ArtifactInfo | None:
        with closing(connect(self.resolver.db_path)) as conn:
            return self.current_in(conn, video_id, artifact_type, variant)

    @staticmethod
    def current_in(conn: sqlite3.Connection, video_id: str, artifact_type: str, variant: str = "") -> ArtifactInfo | None:
        row = conn.execute(
            "SELECT * FROM stage_artifacts WHERE video_id = ? AND artifact_type = ? AND variant = ? AND is_current = 1",
            (video_id, artifact_type, variant),
        ).fetchone()
        return _info(row) if row else None

    def matching(self, video_id: str, artifact_type: str, variant: str, model_ref: str | None,
                 params: Mapping[str, Any] | None) -> ArtifactInfo | None:
        """The current artifact if it is not stale: same producer model and parameters (rule 2)."""
        found = self.current(video_id, artifact_type, variant)
        if found and found.model_ref == model_ref and found.params_hash == params_hash(params):
            if self.resolver.physical(found.path).is_file():
                return found
        return None

    def latest(self, video_id: str, artifact_type: str, variant: str = "") -> ArtifactInfo | None:
        """The newest artifact of the type, current or not (a correction marks the pivot stale, but a scoped re-run
        still reuses its unchanged items)."""
        with closing(connect(self.resolver.db_path)) as conn:
            row = conn.execute(
                "SELECT * FROM stage_artifacts WHERE video_id = ? AND artifact_type = ? AND variant = ?"
                " ORDER BY is_current DESC, created_at DESC, rowid DESC LIMIT 1", (video_id, artifact_type, variant)).fetchone()
        return _info(row) if row else None

    def read(self, info: ArtifactInfo) -> dict[str, Any]:
        """The whole envelope."""
        return json.loads(self.resolver.physical(info.path).read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    def read_data(self, video_id: str, artifact_type: str, variant: str = "") -> dict[str, Any] | None:
        info = self.current(video_id, artifact_type, variant)
        return self.read(info)["data"] if info else None

    # Writing --------------------------------------------------------------------------------------------
    def write(
        self,
        *,
        video_id: str,
        artifact_type: str,
        data: Mapping[str, Any],
        variant: str = "",
        model_ref: str | None = None,
        params: Mapping[str, Any] | None = None,
        inputs: Sequence[str] = (),
        pipeline_version: str = PIPELINE_VERSION,
        artifact_id: str | None = None,
    ) -> ArtifactInfo:
        """``artifact_id``: chosen by the caller when the data must name its own artifact (the ``records`` payloads)."""
        artifact_id = artifact_id or str(uuid.uuid4())
        created_at = utc_now_iso()
        envelope = {
            "artifact_type": artifact_type, "schema_version": "1.0", "artifact_id": artifact_id, "video_id": video_id,
            "variant": variant, "created_at": created_at,
            "producer": {"model_ref": model_ref, "params_hash": params_hash(params), "pipeline_version": pipeline_version},
            "inputs": list(dict.fromkeys(inputs)), "data": data,
        }
        validate("stage_artifacts.schema.json", None, envelope)  # raises ContractViolation: nothing is written
        stamp = from_iso(created_at).strftime("%Y%m%dT%H%M%SZ")
        logical = f"local-storage/artifacts/{video_id}/{artifact_type}/{stamp}_{artifact_id[:8]}.json"
        payload = json.dumps(envelope, ensure_ascii=False, indent=2).encode("utf-8")
        path = self.resolver.write_atomic(logical, payload)  # tmp/ first, then renamed into place
        info = ArtifactInfo(artifact_id, video_id, artifact_type, variant, logical, hashlib.sha256(payload).hexdigest(),
                            len(payload), model_ref, envelope["producer"]["params_hash"], created_at)  # type: ignore[index]
        try:
            with closing(connect(self.resolver.db_path)) as conn:
                with transaction(conn):
                    self._register(conn, info, envelope["inputs"])  # type: ignore[arg-type]
                self.write_manifest(video_id, conn)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return info

    def _register(self, conn: sqlite3.Connection, info: ArtifactInfo, inputs: list[str]) -> None:
        superseded = [r["artifact_id"] for r in conn.execute(
            "SELECT artifact_id FROM stage_artifacts WHERE video_id = ? AND artifact_type = ? AND variant = ? AND is_current = 1",
            (info.video_id, info.artifact_type, info.variant))]
        conn.execute(
            "UPDATE stage_artifacts SET is_current = 0 WHERE video_id = ? AND artifact_type = ? AND variant = ? AND is_current = 1",
            (info.video_id, info.artifact_type, info.variant))
        conn.execute(
            "INSERT INTO stage_artifacts (artifact_id, video_id, artifact_type, variant, path, sha256, size_bytes, schema_version,"
            " model_ref, params_hash, inputs, is_current, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, '1.0', ?, ?, ?, 1, ?)",
            (info.artifact_id, info.video_id, info.artifact_type, info.variant, info.path, info.sha256, info.size_bytes,
             info.model_ref, info.params_hash, json.dumps(inputs), info.created_at))
        self.mark_stale(conn, info.video_id, superseded)

    @staticmethod
    def mark_stale(conn: sqlite3.Connection, video_id: str, superseded: Sequence[str]) -> list[str]:
        """Rule 2: everything built (through ``inputs``) from a superseded artifact is stale too. Stale = not current."""
        stale: list[str] = []
        frontier = list(superseded)
        while frontier:
            marks = ",".join("?" for _ in frontier)
            rows = conn.execute(
                f"SELECT DISTINCT a.artifact_id FROM stage_artifacts a, json_each(a.inputs) j"
                f" WHERE a.video_id = ? AND a.is_current = 1 AND j.value IN ({marks})", (video_id, *frontier)).fetchall()
            frontier = [r["artifact_id"] for r in rows]
            for artifact_id in frontier:
                conn.execute("UPDATE stage_artifacts SET is_current = 0 WHERE artifact_id = ?", (artifact_id,))
            stale.extend(frontier)
        return stale

    # The manifest ---------------------------------------------------------------------------------------
    def write_manifest(self, video_id: str, conn: sqlite3.Connection | None = None) -> None:
        """Rewrite ``manifest.json`` (the one file that changes in place): the video and its current artifacts."""
        own = conn is None
        conn = conn or connect(self.resolver.db_path)
        try:
            video = conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
            if video is None:
                return
            current = {
                manifest_key(r["artifact_type"], r["variant"]): {"artifact_id": r["artifact_id"], "path": r["path"], "sha256": r["sha256"]}
                for r in conn.execute("SELECT * FROM stage_artifacts WHERE video_id = ? AND is_current = 1 AND artifact_type != 'manifest'",
                                      (video_id,))
            }
        finally:
            if own:
                conn.close()
        data = {
            "video": {
                "sha256": video["sha256"], "source_type": video["source_type"], "original_filename": video["original_filename"],
                "title": video["title"], "source_url": video["source_url"], "youtube_id": video["youtube_id"],
                "size_bytes": video["size_bytes"], "original_path": video["original_path"],
                "playback_path": video["playback_path"], "audio_path": video["audio_path"],
                "poster_path": video["poster_path"], "registered_at": video["created_at"],
            },
            "current": current,
        }
        envelope = {
            "artifact_type": "manifest", "schema_version": "1.0", "artifact_id": str(uuid.uuid4()), "video_id": video_id,
            "variant": "", "created_at": utc_now_iso(),
            "producer": {"model_ref": None, "params_hash": params_hash({}), "pipeline_version": PIPELINE_VERSION},
            "inputs": [], "data": data,
        }
        validate("stage_artifacts.schema.json", None, envelope)
        self.resolver.write_atomic(f"local-storage/artifacts/{video_id}/manifest.json",
                                   json.dumps(envelope, ensure_ascii=False, indent=2).encode("utf-8"))
