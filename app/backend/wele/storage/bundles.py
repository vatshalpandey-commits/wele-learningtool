"""Portable library bundles, ``.welepack`` (I11, BUNDLE_FORMAT.md, WF-08 sections 4 and 5).

A bundle is a ZIP: media stored uncompressed, JSON deflated, ``bundle.json`` last. It never holds audio WAVs, SQLite, vectors,
logs or absolute paths. Import checks everything before it writes anything (:func:`validate_bundle`) and fails with
``E_BUNDLE_INVALID`` naming the first check that failed; vectors are always recomputed by the local embedder, through a
``rerun_stage`` job that starts at ``embedding``.

Checks, in order: ``limits`` (entry count), ``paths`` (every entry name), ``manifest`` (``bundle.json`` against its schema),
``entries`` (listed and present, exact size, exact SHA-256, nothing unlisted), ``artifacts`` (each against
``stage_artifacts.schema.json``, and belongs to the video whose folder it is in).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import shutil
import sqlite3
import uuid
import zipfile
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, BinaryIO

from wele import PIPELINE_VERSION
from wele.contracts.validate import ContractViolation, validate
from wele.errors import WeleError
from wele.ids import is_uuid
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect, transaction
from wele.storage.originals import ArchiveUnavailableError, original_file
from wele.storage.paths import PathResolver
from wele.timeutil import from_iso, utc_now, utc_now_iso
from wele.worker.events import emit_event

log = logging.getLogger("wele.bundles")

FORMAT = "welepack"
FORMAT_VERSION = "1.0"
MAX_VIDEOS = 200
MAX_ENTRIES = 100_000
EXPIRES_AFTER = timedelta(days=7)
BLOCK = 4 * 1024 * 1024
MAX_JSON_BYTES = 256 * 1024 * 1024  # the largest JSON entry an import parses (it is held in memory)
DISK_MARGIN = 1.1  # an import needs the bundle's contents plus this margin free on the data volume
PLAYBACK_STRATEGIES = frozenset({"original", "remux", "transcode"})
_NAME = re.compile(r"^(bundle\.json|videos/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/[A-Za-z0-9_./-]+)$")
_JSON_SUFFIXES = (".json",)
SINGLE_LANGUAGES = ("en", "hi", "ta", "ml")


class BundleInvalid(Exception):
    """An import check failed. ``check`` names it; the message says what was wrong."""

    def __init__(self, check: str, message: str) -> None:
        super().__init__(f"{check}: {message}")
        self.check, self.detail = check, message


def logical_bundle(bundle_id: str) -> str:
    return f"local-storage/bundles/{bundle_id}.welepack"


# Export ---------------------------------------------------------------------------------------------------------

@dataclass
class _Entry:
    source: Path
    name: str
    role: str


def _languages(video: sqlite3.Row, store: ArtifactStore | None = None) -> list[str]:
    """The video's languages for bundle.json: its speech, else the language of its slide text (OCR), else ``en``
    (bundle.schema.json wants at least one, and a silent video with no text has none)."""
    shares = json.loads(video["language_shares"] or "{}")
    found = [k for k in SINGLE_LANGUAGES if shares.get(k)]
    if not found and video["primary_language"] in SINGLE_LANGUAGES:
        found = [video["primary_language"]]
    if not found and store is not None:
        try:
            ocr = store.read_data(video["video_id"], "ocr") or {}
        except Exception:  # noqa: BLE001  (a missing or unreadable artifact just means no slide-text languages)
            ocr = {}
        seen = {str(frame.get("language")) for frame in ocr.get("frames", []) if frame.get("full_text")}
        found = [k for k in SINGLE_LANGUAGES if k in seen]
    return found or ["en"]


def _primary_language(shares: dict[str, Any] | None, languages: list[str]) -> str | None:
    """The imported video's primary language comes from its speech. A video with no speech has none (bundle.json's
    ``languages`` then only names its slide text, or the schema's required placeholder)."""
    if not shares:
        return None
    spoken = {k: float(v) for k, v in shares.items() if k in SINGLE_LANGUAGES and v}
    return max(spoken, key=spoken.__getitem__) if spoken else (languages[0] if languages else None)


def _entries_for(conn: sqlite3.Connection, resolver: PathResolver, store: ArtifactStore, video: sqlite3.Row,
                 include_originals: bool) -> list[_Entry]:
    vid = video["video_id"]
    store.write_manifest(vid, conn)
    entries = [_Entry(resolver.physical(f"local-storage/artifacts/{vid}/manifest.json"), f"videos/{vid}/manifest.json", "manifest")]
    for row in conn.execute("SELECT artifact_type, path FROM stage_artifacts WHERE video_id = ? AND is_current = 1 AND artifact_type != 'manifest'"
                            " ORDER BY artifact_type, path", (vid,)):
        entries.append(_Entry(resolver.physical(row["path"]), f"videos/{vid}/artifacts/{row['artifact_type']}/{Path(row['path']).name}", "artifact"))
    frames = store.read_data(vid, "frames")
    for frame in (frames or {"frames": []})["frames"]:
        entries.append(_Entry(resolver.physical(frame["image_ref"]), f"videos/{vid}/frames/{Path(frame['image_ref']).name}", "frame"))
        entries.append(_Entry(resolver.physical(frame["thumb_ref"]), f"videos/{vid}/frames/thumbs/{Path(frame['thumb_ref']).name}", "thumbnail"))
    if video["poster_path"]:
        entries.append(_Entry(resolver.physical(video["poster_path"]), f"videos/{vid}/media/poster.webp", "poster"))
    original_ext = Path(video["original_path"]).suffix
    if video["playback_strategy"] == "original":  # the source plays directly: it is the playback file
        entries.append(_Entry(original_file(resolver, video, conn), f"videos/{vid}/media/source{original_ext}", "playback"))
    else:
        if video["playback_path"]:
            entries.append(_Entry(resolver.physical(video["playback_path"]), f"videos/{vid}/media/playback.mp4", "playback"))
        if include_originals:
            entries.append(_Entry(original_file(resolver, video, conn), f"videos/{vid}/media/source{original_ext}", "original"))
    return entries


def _write_entry(zf: zipfile.ZipFile, entry: _Entry) -> dict[str, Any]:
    if not entry.source.is_file():
        raise WeleError("E_NOT_FOUND", f"{entry.source.name} is missing, so the video cannot be exported")
    info = zipfile.ZipInfo(entry.name, date_time=utc_now().timetuple()[:6])
    info.compress_type = zipfile.ZIP_DEFLATED if entry.name.endswith(_JSON_SUFFIXES) else zipfile.ZIP_STORED
    digest, size = hashlib.sha256(), 0
    with open(entry.source, "rb") as src, zf.open(info, "w", force_zip64=True) as dst:
        while block := src.read(BLOCK):
            digest.update(block)
            size += len(block)
            dst.write(block)
    return {"path": entry.name, "sha256": digest.hexdigest(), "size_bytes": size, "role": entry.role}


def _write_bytes(zf: zipfile.ZipFile, name: str, data: bytes, role: str) -> dict[str, Any]:
    info = zipfile.ZipInfo(name, date_time=utc_now().timetuple()[:6])
    info.compress_type = zipfile.ZIP_DEFLATED
    zf.writestr(info, data)
    return {"path": name, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data), "role": role}


def export_bundle(resolver: PathResolver, bundle_id: str, video_ids: list[str], include_originals: bool, *,
                  embed_model_ref: str | None = None, progress: Callable[[int, int], None] | None = None,
                  should_stop: Callable[[], bool] | None = None, include_notes: bool = False) -> Path:
    """Write ``local-storage/bundles/<bundle_id>.welepack``. Raises :class:`WeleError` (``E_NOT_FOUND``, ``E_CONFLICT``,
    ``E_ARCHIVE_UNAVAILABLE``) before any partial bundle is left behind."""
    store = ArtifactStore(resolver)
    target = resolver.physical(logical_bundle(bundle_id))
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with closing(connect(resolver.db_path)) as conn:
        videos = []
        for video_id in video_ids:
            row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
            if row is None:
                raise WeleError("E_NOT_FOUND", f"No video {video_id}")
            if row["status"] != "ready":
                raise WeleError("E_CONFLICT", f"Video {row['title']!r} is not Ready")
            videos.append(row)
        if embed_model_ref is None:
            embed_model_ref = _embed_ref(conn, store, videos)
        try:
            plan = [(row, _entries_for(conn, resolver, store, row, include_originals)) for row in videos]
        except ArchiveUnavailableError as error:
            raise WeleError("E_ARCHIVE_UNAVAILABLE", str(error)) from None
        total = sum(len(entries) for _, entries in plan)
        done = 0
        manifest_videos = []
        try:
            with zipfile.ZipFile(partial, "w", allowZip64=True) as zf:
                for row, entries in plan:
                    files = []
                    for entry in entries:
                        if should_stop and should_stop():
                            raise InterruptedError("export cancelled")
                        files.append(_write_entry(zf, entry))
                        done += 1
                        if progress:
                            progress(done, total)
                    if include_notes:  # ADR-0025: personal notes travel only when the user asks
                        from wele.storage.notes import notes_for_bundle

                        rows = notes_for_bundle(conn, row["video_id"])
                        if rows:
                            files.append(_write_bytes(zf, f"videos/{row['video_id']}/notes.json",
                                                      json.dumps(rows, ensure_ascii=False, indent=1).encode("utf-8"), "notes"))
                    manifest_videos.append({"video_id": row["video_id"], "sha256": row["sha256"], "title": row["title"],
                                            "duration_s": float(row["duration_s"] or 0.001), "languages": _languages(row, store), "files": files})
                bundle = {"format": FORMAT, "format_version": FORMAT_VERSION, "bundle_id": bundle_id, "created_at": utc_now_iso(),
                          "pipeline_version": PIPELINE_VERSION, "embed_model_ref": embed_model_ref,
                          "include_originals": include_originals, "videos": manifest_videos}
                validate("bundle.schema.json", None, bundle)
                zf.writestr(zipfile.ZipInfo("bundle.json", date_time=utc_now().timetuple()[:6]), json.dumps(bundle, indent=1),
                            compress_type=zipfile.ZIP_DEFLATED)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    return target


def _embed_ref(conn: sqlite3.Connection, store: ArtifactStore, videos: list[sqlite3.Row]) -> str:
    """The embedder named in the first video's records (the bundle only describes it; vectors are never included)."""
    for video in videos:
        data = store.read_data(video["video_id"], "records")
        if data and data["records"]:
            return str(data["records"][0].get("embed_model") or "embed.bge-m3@unresolved")
    row = conn.execute("SELECT embed_model_ref FROM index_versions WHERE status = 'active' LIMIT 1").fetchone() \
        if _has_table(conn, "index_versions") else None
    return str(row["embed_model_ref"]) if row else "embed.bge-m3@unresolved"


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None


# Validation -----------------------------------------------------------------------------------------------------

def check_name(name: str, *, directory: bool = False) -> str | None:
    """Why an entry name is unsafe, or None."""
    if not name.isascii():
        return "the name is not ASCII"
    if "\\" in name or name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        return "the name is absolute or uses a backslash or drive letter"
    if any(part in ("..", ".", "") for part in name.rstrip("/").split("/")):
        return "the name contains '..' or an empty part"
    if not directory and not _NAME.fullmatch(name):
        return "the name is not bundle.json or inside videos/<video_id>/"
    return None


def _stream(zf: zipfile.ZipFile, info: zipfile.ZipInfo, declared: int, sink: BinaryIO | None = None) -> str:
    """SHA-256 of an entry, reading at most ``declared`` bytes (a larger entry is a decompression bomb)."""
    digest, size = hashlib.sha256(), 0
    with zf.open(info) as handle:
        while block := handle.read(BLOCK):
            size += len(block)
            if size > declared:
                raise BundleInvalid("entries", f"{info.filename} is larger than the {declared} bytes it declares")
            digest.update(block)
            if sink is not None:
                sink.write(block)
    if size != declared:
        raise BundleInvalid("entries", f"{info.filename} is {size} bytes, not the {declared} it declares")
    return digest.hexdigest()


def _read_json(zf: zipfile.ZipFile, info: zipfile.ZipInfo, declared: int) -> Any:
    """A JSON entry, parsed. Its size is limited by this importer, not by what the bundle declares."""
    if declared > MAX_JSON_BYTES:
        raise BundleInvalid("limits", f"{info.filename} is {declared} bytes; a JSON entry may be at most {MAX_JSON_BYTES}")
    sink = io.BytesIO()
    _stream(zf, info, declared, sink)
    return json.loads(sink.getvalue().decode("utf-8"))


def _own_path(video_id: str, value: Any, what: str) -> None:
    """A media path named inside a bundle must lie in the folders of the video it arrived with. The schema only asks
    for *some* video's folder, and reclaim, archiving and the player later act on whatever the ``videos`` row names."""
    if value is None:
        return
    if not isinstance(value, str) or not value.startswith((f"local-storage/videos/{video_id}/", f"local-storage/frames/{video_id}/")):
        raise BundleInvalid("artifacts", f"{what} of video {video_id} points outside that video's folders")


def check_envelope_paths(video_id: str, envelope: dict[str, Any]) -> None:
    data, kind = envelope["data"], envelope["artifact_type"]
    if kind == "manifest":
        video = data["video"]
        for key in ("original_path", "playback_path", "poster_path"):
            _own_path(video_id, video.get(key), key)
    elif kind == "frames":
        for frame in data.get("frames", []):
            _own_path(video_id, frame.get("image_ref"), "image_ref")
            _own_path(video_id, frame.get("thumb_ref"), "thumb_ref")
    elif kind == "probe" and data.get("playback_strategy") not in PLAYBACK_STRATEGIES:
        raise BundleInvalid("artifacts", f"video {video_id} has an unknown playback strategy")


@dataclass
class Validated:
    manifest: dict[str, Any]
    envelopes: dict[str, dict[str, Any]] = field(default_factory=dict)  # entry name -> artifact envelope (parsed once)
    notes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # entry name -> the notes of one video (ADR-0025)


def validate_bundle(zf: zipfile.ZipFile, *, free_bytes: int | None = None) -> Validated:
    """Run every import check. Raises :class:`BundleInvalid` for the first one that fails. Writes nothing.
    ``free_bytes`` is the free space on the data volume: a bundle that would not fit is refused before it is unpacked."""
    infos = [i for i in zf.infolist() if not i.is_dir()]
    if len(zf.infolist()) > MAX_ENTRIES:
        raise BundleInvalid("limits", f"the bundle has {len(zf.infolist())} entries; the limit is {MAX_ENTRIES}")
    for info in zf.infolist():
        why = check_name(info.filename, directory=info.is_dir())
        if why:
            raise BundleInvalid("paths", f"{info.filename!r}: {why}")
    names = [i.filename for i in infos]
    if len(set(names)) != len(names):
        raise BundleInvalid("paths", "the bundle lists the same entry twice")
    if "bundle.json" not in names:
        raise BundleInvalid("manifest", "bundle.json is missing")
    try:
        manifest = json.loads(zf.read("bundle.json").decode("utf-8"))
        validate("bundle.schema.json", None, manifest)
    except (ValueError, ContractViolation) as error:
        raise BundleInvalid("manifest", f"bundle.json is not valid: {error}") from None
    listed: dict[str, dict[str, Any]] = {}
    for video in manifest["videos"]:
        for entry in video["files"]:
            if not entry["path"].startswith(f"videos/{video['video_id']}/"):
                raise BundleInvalid("paths", f"{entry['path']!r} is outside its video's folder")
            if entry["path"] in listed:
                raise BundleInvalid("entries", f"{entry['path']} is listed twice")
            listed[entry["path"]] = entry
    unlisted = sorted(set(names) - set(listed) - {"bundle.json"})
    if unlisted:
        raise BundleInvalid("entries", f"{unlisted[0]} is in the bundle but not listed in bundle.json")
    by_name = {i.filename: i for i in infos}
    for path, entry in listed.items():
        if path not in by_name:
            raise BundleInvalid("entries", f"{path} is listed but missing")
        if by_name[path].file_size != entry["size_bytes"]:
            raise BundleInvalid("entries", f"{path} is {by_name[path].file_size} bytes, not the {entry['size_bytes']} it declares")
    total = sum(entry["size_bytes"] for entry in listed.values())
    if free_bytes is not None and total * DISK_MARGIN > free_bytes:
        raise BundleInvalid("limits", f"the bundle unpacks to {total} bytes and only {free_bytes} bytes are free")
    result = Validated(manifest)
    for path, entry in listed.items():
        if _stream(zf, by_name[path], entry["size_bytes"]) != entry["sha256"]:
            raise BundleInvalid("entries", f"{path} does not match its SHA-256")
        if entry["role"] in ("artifact", "manifest"):
            try:
                envelope = _read_json(zf, by_name[path], entry["size_bytes"])
                validate("stage_artifacts.schema.json", None, envelope)
            except (ValueError, ContractViolation) as error:
                raise BundleInvalid("artifacts", f"{path} is not a valid artifact: {error}") from None
            if path.split("/")[1] != envelope["video_id"]:
                raise BundleInvalid("artifacts", f"{path} belongs to another video")
            check_envelope_paths(envelope["video_id"], envelope)
            result.envelopes[path] = envelope
        elif entry["role"] == "notes":
            result.notes[path] = _check_notes(path, _read_json(zf, by_name[path], entry["size_bytes"]))
    return result


def _check_notes(path: str, value: Any) -> list[dict[str, Any]]:
    """A bundle's notes.json (ADR-0025): a list of notes with the fields and limits of the notes table."""
    from wele.storage.notes import MAX_TEXT, NOTE_ID_RE

    if path.rsplit("/", 1)[-1] != "notes.json" or path.count("/") != 2 or not isinstance(value, list) or len(value) > 10_000:
        raise BundleInvalid("entries", f"{path} is not a notes file")
    for note in value:
        ok = (isinstance(note, dict) and isinstance(note.get("note_id"), str) and NOTE_ID_RE.fullmatch(note["note_id"])
              and isinstance(note.get("t_seconds"), (int, float)) and note["t_seconds"] >= 0
              and isinstance(note.get("text", ""), str) and len(note.get("text", "")) <= MAX_TEXT
              and (note.get("quote") is None or (isinstance(note["quote"], str) and len(note["quote"]) <= MAX_TEXT))
              and (note.get("thumb") is None or (isinstance(note["thumb"], str) and len(note["thumb"]) <= 300)))
        if not ok:
            raise BundleInvalid("entries", f"{path} holds a note that is not valid")
    return value


# Import ---------------------------------------------------------------------------------------------------------

@dataclass
class ImportReport:
    imported: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # already in the library (same SHA-256)
    older_pipeline: list[str] = field(default_factory=list)


def _destination(video_id: str, path: str) -> str:
    """The logical path a bundle entry is restored to."""
    rest = path.split("/", 2)[2]
    if rest == "manifest.json":
        return f"local-storage/artifacts/{video_id}/manifest.json"
    if rest.startswith("artifacts/"):
        return f"local-storage/artifacts/{video_id}/{rest[len('artifacts/'):]}"
    if rest.startswith("frames/"):
        return f"local-storage/frames/{video_id}/{rest[len('frames/'):]}"
    if rest == "media/poster.webp":
        return f"local-storage/videos/{video_id}/poster.webp"
    if rest == "media/playback.mp4":
        return f"local-storage/videos/{video_id}/playback.mp4"
    if rest.startswith("media/source."):
        return f"local-storage/videos/{video_id}/{rest[len('media/'):]}"
    raise BundleInvalid("paths", f"{path!r} has no place in the library")


def import_bundle(resolver: PathResolver, bundle_path: Path, *, progress: Callable[[int, int], None] | None = None,
                  job_id: str | None = None, should_stop: Callable[[], bool] | None = None) -> ImportReport:
    """Validate the bundle, then restore each video that is not already in the library. Each new video gets its rows, then a
    ``rerun_stage`` job from ``embedding`` that recomputes its vectors with the local embedder and makes it Ready."""
    report = ImportReport()
    try:
        zf = zipfile.ZipFile(bundle_path)
    except zipfile.BadZipFile:
        raise BundleInvalid("manifest", "the file is not a ZIP archive") from None
    with zf:
        validated = validate_bundle(zf, free_bytes=shutil.disk_usage(_existing(resolver.data_root)).free)
        manifest = validated.manifest
        total = sum(len(v["files"]) for v in manifest["videos"])
        done = 0
        for video in manifest["videos"]:
            vid = video["video_id"]
            with closing(connect(resolver.db_path)) as conn:
                if conn.execute("SELECT 1 FROM videos WHERE sha256 = ? OR video_id = ?", (video["sha256"], vid)).fetchone():
                    report.skipped.append(vid)
                    done += len(video["files"])
                    continue
            placed: list[Path] = []
            try:
                for entry in video["files"]:
                    if should_stop and should_stop():
                        raise InterruptedError("import cancelled")
                    if entry["role"] == "notes":  # rows, not a file (ADR-0025)
                        done += 1
                        continue
                    target = resolver.physical(_destination(vid, entry["path"]))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_name(target.name + ".part")
                    with open(tmp, "wb") as sink:
                        _stream(zf, zf.getinfo(entry["path"]), entry["size_bytes"], sink)
                    tmp.replace(target)
                    placed.append(target)
                    done += 1
                    if progress:
                        progress(done, total)
                _register_video(resolver, manifest, video, validated, report)
            except BaseException:
                for path in placed:  # nothing of a half-imported video stays
                    path.unlink(missing_ok=True)
                for folder in ("videos", "artifacts", "frames"):
                    shutil.rmtree(resolver.physical(f"local-storage/{folder}/{vid}"), ignore_errors=True)
                raise
            report.imported.append(vid)
    return report


def _existing(path: Path) -> Path:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def _register_video(resolver: PathResolver, manifest: dict[str, Any], video: dict[str, Any], validated: Validated,
                    report: ImportReport) -> None:
    vid = video["video_id"]
    envelopes = {p: e for p, e in validated.envelopes.items() if p.startswith(f"videos/{vid}/")}
    manifest_env = envelopes.get(f"videos/{vid}/manifest.json")
    if manifest_env is None:
        raise BundleInvalid("artifacts", f"video {vid} has no manifest.json")
    info = manifest_env["data"]["video"]
    probe = next((e["data"] for e in envelopes.values() if e["artifact_type"] == "probe"), None) or {}
    pv = probe.get("video") or {}
    audio = probe.get("audio")
    vad = next((e["data"] for e in envelopes.values() if e["artifact_type"] == "vad_lid"), None) or {}
    shares = vad.get("language_shares")
    original_path = info.get("original_path") or f"local-storage/videos/{vid}/source.mp4"
    now = utc_now_iso()
    files = {f["path"]: f for f in video["files"]}
    with closing(connect(resolver.db_path)) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO videos (video_id, sha256, source_type, original_filename, title, source_url, youtube_id, size_bytes, duration_s,"
            " container, video_codec, audio_codec, width, height, fps, has_audio, playback_strategy, original_path, playback_path,"
            " audio_path, poster_path, primary_language, language_shares, status, progress, pipeline_version, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, 'indexing', 0.9, ?, ?, ?)",
            (vid, video["sha256"], info.get("source_type", "upload"), info.get("original_filename") or f"{vid}.mp4",
             video["title"], info.get("source_url"), None, info.get("size_bytes") or 1, video["duration_s"], probe.get("container"),
             pv.get("codec"), audio.get("codec") if audio else None, pv.get("width"), pv.get("height"), pv.get("fps"),
             1 if audio else 0, probe.get("playback_strategy"), original_path, info.get("playback_path"), info.get("poster_path"),
             _primary_language(shares, video["languages"]), json.dumps(shares) if shares else None, manifest["pipeline_version"], info.get("registered_at") or now, now))
        for path, envelope in envelopes.items():
            if envelope["artifact_type"] == "manifest":
                continue
            if envelope["producer"]["pipeline_version"] != PIPELINE_VERSION and manifest["pipeline_version"] not in report.older_pipeline:
                report.older_pipeline.append(manifest["pipeline_version"])
            conn.execute(
                "INSERT INTO stage_artifacts (artifact_id, video_id, artifact_type, variant, path, sha256, size_bytes, schema_version,"
                " model_ref, params_hash, inputs, is_current, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, '1.0', ?, ?, ?, 1, ?)",
                (envelope["artifact_id"], vid, envelope["artifact_type"], envelope["variant"], _destination(vid, path),
                 files[path]["sha256"], files[path]["size_bytes"],
                 envelope["producer"].get("model_ref"), envelope["producer"]["params_hash"], json.dumps(envelope["inputs"]),
                 envelope["created_at"]))
        counts = _counts(envelopes)
        conn.execute("UPDATE videos SET segment_count = ?, frame_count = ?, record_count = ? WHERE video_id = ?",
                     (counts["segments"], counts["frames"], counts["records"], vid))
        from wele import jobs

        notes_path = f"videos/{vid}/notes.json"
        if notes_path in validated.notes:
            from wele.storage.notes import import_notes

            import_notes(conn, vid, validated.notes[notes_path])
        job_id = jobs.create_rerun(conn, vid, "embedding", {"imported_from_bundle": manifest["bundle_id"]})
        emit_event(conn, "status_changed", "Imported from a bundle; computing vectors", video_id=vid, job_id=job_id,
                   data={"scope": "video", "old": None, "new": "indexing", "progress": 0.9, "job_type": "rerun_stage"})


def _counts(envelopes: dict[str, dict[str, Any]]) -> dict[str, int]:
    out = {"segments": 0, "frames": 0, "records": 0}
    for envelope in envelopes.values():
        data = envelope["data"]
        if envelope["artifact_type"] == "asr_segments":
            out["segments"] = len(data.get("segments", []))
        elif envelope["artifact_type"] == "frames":
            out["frames"] = len(data.get("frames", []))
        elif envelope["artifact_type"] == "records":
            out["records"] = len(data.get("records", []))
    return out


# Listing and expiry ---------------------------------------------------------------------------------------------

def export_row(conn: sqlite3.Connection, resolver: PathResolver, job: sqlite3.Row) -> dict[str, Any]:
    """The API's ``BundleExport`` for a ``bundle_export`` job (the job's parameters carry everything; there is no table)."""
    params = json.loads(job["params"] or "{}")
    bundle_id = params["bundle_id"]
    created = from_iso(job["created_at"])
    expires = created + EXPIRES_AFTER
    path = resolver.physical(logical_bundle(bundle_id))
    if job["status"] == "succeeded":
        status = "ready" if path.is_file() and utc_now() < expires else "expired"
    elif job["status"] in ("failed", "cancelled"):
        status = "failed"
    else:
        status = "building"
    size = path.stat().st_size if status == "ready" else None
    return {"bundle_id": bundle_id, "status": status, "job_id": job["job_id"], "video_count": len(params["video_ids"]),
            "size_bytes": size, "download_url": f"/media/bundles/{bundle_id}" if status == "ready" else None,
            "created_at": job["created_at"], "expires_at": expires.strftime("%Y-%m-%dT%H:%M:%S.") + f"{expires.microsecond // 1000:03d}Z"}


def list_exports(conn: sqlite3.Connection, resolver: PathResolver) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM jobs WHERE job_type = 'bundle_export' ORDER BY created_at DESC").fetchall()
    return [export_row(conn, resolver, row) for row in rows if json.loads(row["params"] or "{}").get("bundle_id")]


def delete_expired(conn: sqlite3.Connection, resolver: PathResolver) -> int:
    """Delete bundle files seven days after their export was created. Returns how many were deleted."""
    removed = 0
    for row in conn.execute("SELECT * FROM jobs WHERE job_type = 'bundle_export'").fetchall():
        bundle_id = json.loads(row["params"] or "{}").get("bundle_id")
        if not bundle_id or utc_now() < from_iso(row["created_at"]) + EXPIRES_AFTER:
            continue
        path = resolver.physical(logical_bundle(bundle_id))
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


def delete_export(conn: sqlite3.Connection, resolver: PathResolver, bundle_id: str) -> bool:
    """Delete the file of one export and its job record. False when there is no such export."""
    if not is_uuid(bundle_id):
        return False
    for row in conn.execute("SELECT * FROM jobs WHERE job_type = 'bundle_export'").fetchall():
        if json.loads(row["params"] or "{}").get("bundle_id") == bundle_id:
            if row["status"] in ("queued", "running"):
                raise WeleError("E_CONFLICT", "This export is still being built. Cancel its job first.")
            resolver.physical(logical_bundle(bundle_id)).unlink(missing_ok=True)
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (row["job_id"],))
            conn.commit()
            return True
    return False


def new_bundle_id() -> str:
    return str(uuid.uuid4())
