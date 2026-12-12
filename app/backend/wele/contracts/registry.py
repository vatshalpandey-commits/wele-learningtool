"""The JSON Schemas of the contracts (I6), registered by their ``$id``.

Every schema in ``specs/data-contracts/schemas/`` and ``specs/api/schemas/`` has an ``$id`` such as
``https://wele.local/schemas/common.schema.json``. A ``$ref`` like ``common.schema.json#/$defs/uuid``
resolves against the ``$id`` of the file it appears in, so one registry keyed by ``$id`` resolves
every cross-file reference, offline. The code generator, the validators and the tests all use it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from wele.config import find_repo_root

SCHEMA_BASE_URI = "https://wele.local/schemas/"
SCHEMA_DIRS = ("specs/data-contracts/schemas", "specs/api/schemas")


class SchemaError(Exception):
    """A schema file is broken: bad $id, unresolved $ref, or not valid JSON Schema."""


def schema_files(repo_root: Path | None = None) -> list[Path]:
    root = repo_root or find_repo_root()
    files = [path for folder in SCHEMA_DIRS for path in sorted((root / folder).glob("*.json"))]
    if not files:
        raise SchemaError(f"No JSON Schemas found under {root / 'specs'}")
    return files


def _iter_refs(node: Any, pointer: str = "#") -> list[tuple[str, str]]:
    """Every ``$ref`` in a schema, with the JSON pointer of the place it sits in."""
    found: list[tuple[str, str]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "$ref" and isinstance(value, str):
                found.append((pointer, value))
            else:
                found.extend(_iter_refs(value, f"{pointer}/{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_iter_refs(value, f"{pointer}/{index}"))
    return found


@dataclass(frozen=True)
class SchemaRegistry:
    schemas: dict[str, dict[str, Any]]  # $id -> schema
    paths: dict[str, Path]  # $id -> file
    registry: Registry

    @classmethod
    def load(cls, repo_root: Path | None = None, *, check: bool = True) -> SchemaRegistry:
        schemas: dict[str, dict[str, Any]] = {}
        paths: dict[str, Path] = {}
        for path in schema_files(repo_root):
            schema = json.loads(path.read_text(encoding="utf-8"))
            schema_id = schema.get("$id")
            expected = SCHEMA_BASE_URI + path.name
            if schema_id != expected:
                raise SchemaError(f"{path.name}: $id must be {expected}, found {schema_id!r}")
            if schema_id in schemas:
                raise SchemaError(f"{path.name}: $id {schema_id} is used by two files")
            schemas[schema_id] = schema
            paths[schema_id] = path
        registry = Registry().with_resources(
            (schema_id, Resource.from_contents(schema, default_specification=DRAFT202012))
            for schema_id, schema in schemas.items()
        )
        loaded = cls(schemas, paths, registry)
        if check:
            loaded.check()
        return loaded

    # Lookup ---------------------------------------------------------------------------------------------
    def schema_id(self, file_name: str) -> str:
        return SCHEMA_BASE_URI + file_name

    def resolve(self, ref: str, *, base: str | None = None) -> Any:
        """The schema a ``$ref`` points to. ``ref`` may be absolute or relative to ``base`` (an ``$id``)."""
        resolver = self.registry.resolver(base_uri=base or "")
        try:
            return resolver.lookup(ref).contents
        except Unresolvable as error:
            raise SchemaError(f"Unresolved $ref {ref!r} (base {base!r}): {error}") from None

    def validator(self, file_name: str, definition: str | None = None) -> Draft202012Validator:
        """A validator for a whole schema file, or for one of its ``$defs``."""
        target = self.schema_id(file_name) + (f"#/$defs/{definition}" if definition else "")
        if self.schema_id(file_name) not in self.schemas:
            raise SchemaError(f"No schema named {file_name}")
        self.resolve(target)  # fail early if the definition does not exist
        return Draft202012Validator({"$ref": target}, registry=self.registry)

    # Checks ---------------------------------------------------------------------------------------------
    def check(self) -> None:
        """Every schema is valid JSON Schema and every ``$ref`` resolves."""
        problems: list[str] = []
        for schema_id, schema in self.schemas.items():
            name = self.paths[schema_id].name
            try:
                Draft202012Validator.check_schema(schema)
            except Exception as error:  # jsonschema.SchemaError
                problems.append(f"{name}: not valid JSON Schema 2020-12: {getattr(error, 'message', error)}")
            for pointer, ref in _iter_refs(schema):
                try:
                    self.resolve(ref, base=schema_id)
                except SchemaError as error:
                    problems.append(f"{name} at {pointer}: {error}")
        if problems:
            raise SchemaError("\n".join(problems))
