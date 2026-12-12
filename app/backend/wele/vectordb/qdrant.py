"""Qdrant (M6, QDRANT_COLLECTION.md): the REST client, the collection layout, the alias and ``index_versions``.

The application only talks to the alias ``video_chunks``. The physical collection is ``video_chunks__bge-m3__v<N>``;
``index_versions`` records each one, with exactly one ``active``. :func:`ensure_collection` creates ``v1`` with its
payload indexes and the alias on first use. Every HTTP call goes through the offline guard (loopback only).
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing
from typing import Any

import httpx

from wele.storage.db import connect, transaction
from wele.timeutil import utc_now_iso

log = logging.getLogger("wele.vectordb")

ALIAS = "video_chunks"
UPSERT_BATCH = 128
DENSE = ("dense_orig", "dense_en")
SPARSE = ("sparse_orig", "sparse_en")
HNSW_EF = 128

VECTOR_CONFIG: dict[str, Any] = {
    "vectors": {name: {"size": 1024, "distance": "Cosine", "on_disk": True} for name in DENSE},
    "sparse_vectors": {name: {"index": {"on_disk": False}} for name in SPARSE},
    "hnsw_config": {"m": 16, "ef_construct": 128},
    "quantization_config": {"scalar": {"type": "int8", "quantile": 0.99, "always_ram": True}},
    "on_disk_payload": True,
    "shard_number": 1,
    "replication_factor": 1,
}
# Search settings the retrieval module uses: hnsw_ef 128, rescore with the original vectors.
SEARCH_PARAMS: dict[str, Any] = {"hnsw_ef": HNSW_EF, "quantization": {"rescore": True}}

PAYLOAD_INDEXES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("video_id", {"type": "keyword", "is_tenant": True}),
    ("content_type", {"type": "keyword"}),
    ("language", {"type": "keyword"}),
    ("languages", {"type": "keyword"}),
    ("start_timestamp", {"type": "float"}),
    ("end_timestamp", {"type": "float"}),
    ("visual_kind", {"type": "keyword"}),
    ("embed_model", {"type": "keyword"}),
    ("pipeline_version", {"type": "keyword"}),
)


def collection_name(version: int) -> str:
    return f"{ALIAS}__bge-m3__v{version}"


class QdrantUnavailable(Exception):
    """Qdrant is not reachable, or answered with a server error (``E_QDRANT_UNAVAILABLE``, retried)."""


class QdrantError(Exception):
    """Qdrant rejected a request (a 4xx answer): a bug or a contract problem, not retried."""


def video_filter(video_id: str, content_type: str | None = None) -> dict[str, Any]:
    must: list[dict[str, Any]] = [{"key": "video_id", "match": {"value": video_id}}]
    if content_type is not None:
        must.append({"key": "content_type", "match": {"value": content_type}})
    return {"must": must}


class QdrantClient:
    def __init__(self, http: httpx.Client, base_url: str, *, timeout_s: float = 30.0) -> None:
        self.http = http
        self.base = base_url.rstrip("/")
        self.timeout_s = timeout_s

    @classmethod
    def from_settings(cls, settings: Any, guard: Any) -> QdrantClient:
        return cls(guard.http_client("qdrant"), settings.qdrant_url)

    def close(self) -> None:
        self.http.close()

    # Plumbing ---------------------------------------------------------------------------------------------
    def request(self, method: str, path: str, body: Any = None, *, ok_404: bool = False, **params: Any) -> Any:
        try:
            response = self.http.request(method, self.base + path, json=body, params=params or None, timeout=self.timeout_s)
        except httpx.HTTPError as error:
            raise QdrantUnavailable(f"Qdrant at {self.base} is not reachable: {type(error).__name__}") from None
        if response.status_code == 404 and ok_404:
            return None
        if response.status_code >= 500:
            raise QdrantUnavailable(f"Qdrant answered {response.status_code}: {response.text[:300]}")
        if response.status_code >= 400:
            raise QdrantError(f"Qdrant rejected {method} {path}: {response.status_code} {response.text[:500]}")
        data = response.json() if response.content else {}
        return data.get("result") if isinstance(data, dict) else data

    def version(self) -> str:
        return str(self._root().get("version", ""))

    def _root(self) -> dict[str, Any]:
        try:
            response = self.http.get(self.base + "/", timeout=self.timeout_s)
            response.raise_for_status()
            return response.json()  # type: ignore[no-any-return]
        except httpx.HTTPError as error:
            raise QdrantUnavailable(f"Qdrant at {self.base} is not reachable: {type(error).__name__}") from None

    # Collections and aliases -------------------------------------------------------------------------------
    def collection_exists(self, name: str) -> bool:
        return self.request("GET", f"/collections/{name}", ok_404=True) is not None

    def collection_info(self, name: str) -> dict[str, Any] | None:
        return self.request("GET", f"/collections/{name}", ok_404=True)  # type: ignore[no-any-return]

    def create_collection(self, name: str) -> None:
        self.request("PUT", f"/collections/{name}", VECTOR_CONFIG)
        for field, schema in PAYLOAD_INDEXES:  # all payload indexes before the first upsert
            self.request("PUT", f"/collections/{name}/index", {"field_name": field, "field_schema": schema}, wait="true")

    def delete_collection(self, name: str) -> None:
        self.request("DELETE", f"/collections/{name}", ok_404=True)

    def aliases(self) -> dict[str, str]:
        result = self.request("GET", "/aliases") or {}
        return {a["alias_name"]: a["collection_name"] for a in result.get("aliases", [])}

    def point_alias(self, collection: str, alias: str = ALIAS) -> None:
        """Create or move ``alias`` to ``collection`` in one call (atomic swap)."""
        actions: list[dict[str, Any]] = []
        if alias in self.aliases():
            actions.append({"delete_alias": {"alias_name": alias}})
        actions.append({"create_alias": {"collection_name": collection, "alias_name": alias}})
        self.request("POST", "/collections/aliases", {"actions": actions})

    def snapshot(self, collection: str) -> str:
        result = self.request("POST", f"/collections/{collection}/snapshots", wait="true")
        return str((result or {}).get("name", ""))

    # Points ----------------------------------------------------------------------------------------------
    def upsert(self, collection: str, points: Sequence[dict[str, Any]]) -> None:
        for i in range(0, len(points), UPSERT_BATCH):
            self.request("PUT", f"/collections/{collection}/points", {"points": list(points[i:i + UPSERT_BATCH])}, wait="true")

    def delete_filter(self, collection: str, flt: dict[str, Any]) -> None:
        self.request("POST", f"/collections/{collection}/points/delete", {"filter": flt}, wait="true")

    def delete_ids(self, collection: str, ids: Sequence[str]) -> None:
        if ids:
            self.request("POST", f"/collections/{collection}/points/delete", {"points": list(ids)}, wait="true")

    def set_payload(self, collection: str, payload: dict[str, Any], flt: dict[str, Any]) -> None:
        self.request("POST", f"/collections/{collection}/points/payload", {"payload": payload, "filter": flt}, wait="true")

    def count(self, collection: str, flt: dict[str, Any] | None = None) -> int:
        body: dict[str, Any] = {"exact": True}
        if flt:
            body["filter"] = flt
        return int((self.request("POST", f"/collections/{collection}/points/count", body) or {}).get("count", 0))

    def scroll(self, collection: str, flt: dict[str, Any] | None = None, *, with_vector: bool | list[str] = False,
               page: int = 256) -> Iterator[dict[str, Any]]:
        offset: Any = None
        while True:
            body: dict[str, Any] = {"limit": page, "with_payload": True, "with_vector": with_vector}
            if flt:
                body["filter"] = flt
            if offset is not None:
                body["offset"] = offset
            result = self.request("POST", f"/collections/{collection}/points/scroll", body) or {}
            yield from result.get("points", [])
            offset = result.get("next_page_offset")
            if offset is None:
                return

    def retrieve(self, collection: str, ids: Sequence[str], *, with_vector: bool = False) -> list[dict[str, Any]]:
        if not ids:
            return []
        return list(self.request("POST", f"/collections/{collection}/points",
                                 {"ids": list(ids), "with_payload": True, "with_vector": with_vector}) or [])

    def query(self, collection: str, body: dict[str, Any]) -> list[dict[str, Any]]:
        return list((self.request("POST", f"/collections/{collection}/points/query", body) or {}).get("points", []))


# index_versions -----------------------------------------------------------------------------------------------

def active_version(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM index_versions WHERE status = 'active'").fetchone()  # type: ignore[no-any-return]


def next_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT MAX(index_version) AS n FROM index_versions").fetchone()
    return int(row["n"] or 0) + 1


def register_version(conn: sqlite3.Connection, version: int, embed_model_ref: str, status: str) -> None:
    import json

    config = {**VECTOR_CONFIG, "search": SEARCH_PARAMS, "payload_indexes": [f for f, _ in PAYLOAD_INDEXES]}
    conn.execute(
        "INSERT INTO index_versions (index_version, collection_name, embed_model_ref, vector_config, status, created_at,"
        " activated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (version, collection_name(version), embed_model_ref, json.dumps(config), status, utc_now_iso(),
         utc_now_iso() if status == "active" else None))


def ensure_collection(client: QdrantClient, db_path: Any, embed_model_ref: str) -> str:
    """The physical collection behind the alias, created (``v1``) with its indexes and alias on first use.
    Repairs a missing alias or a missing collection of the active version."""
    with closing(connect(db_path)) as conn:
        active = active_version(conn)
        aliases = client.aliases()
        if active is not None:
            name = str(active["collection_name"])
            if not client.collection_exists(name):
                log.warning("The active Qdrant collection %s is missing: creating it empty (run `wele index rebuild`)", name)
                client.create_collection(name)
            if aliases.get(ALIAS) != name:
                client.point_alias(name)
            return name
        if ALIAS in aliases:  # Qdrant has an index that SQLite lost (wele library recover)
            name = aliases[ALIAS]
            version = int(name.rsplit("__v", 1)[1]) if "__v" in name else next_version(conn)
            with transaction(conn):
                if conn.execute("SELECT 1 FROM index_versions WHERE index_version = ?", (version,)).fetchone():
                    conn.execute("UPDATE index_versions SET status = 'active', activated_at = ? WHERE index_version = ?",
                                 (utc_now_iso(), version))
                else:
                    register_version(conn, version, embed_model_ref, "active")
            return name
        version = next_version(conn)
        name = collection_name(version)
        if not client.collection_exists(name):
            client.create_collection(name)
        client.point_alias(name)
        with transaction(conn):
            register_version(conn, version, embed_model_ref, "active")
        log.info("Created the Qdrant collection %s behind the alias %s", name, ALIAS)
        return name


def update_point_count(client: QdrantClient, db_path: Any, collection: str) -> int:
    count = client.count(collection)
    with closing(connect(db_path)) as conn, transaction(conn):
        conn.execute("UPDATE index_versions SET point_count = ? WHERE collection_name = ?", (count, collection))
    return count


def aliases_target(client: QdrantClient) -> str | None:
    """The collection the alias points at, or None."""
    return client.aliases().get(ALIAS)
