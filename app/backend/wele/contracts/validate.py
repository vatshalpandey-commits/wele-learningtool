"""Validate data against the contract schemas (I6).

The generated Pydantic models give typed objects. This module checks a plain value against the JSON
Schema itself, so rules Pydantic cannot express (``minProperties``, ``if/then/else``, ``uniqueItems``
...) are enforced too. Later prompts use it for artifacts, vector records and bundle manifests.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from wele.contracts.registry import SchemaRegistry


@dataclass(frozen=True)
class Violation:
    path: tuple[str | int, ...]
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {"loc": [str(part) for part in self.path], "msg": self.message}


class ContractViolation(ValueError):
    """The value does not satisfy the schema. ``violations`` lists every problem found."""

    def __init__(self, target: str, violations: list[Violation]) -> None:
        self.target = target
        self.violations = violations
        shown = "; ".join(
            f"{'.'.join(str(p) for p in v.path) or '<root>'}: {v.message}" for v in violations[:5]
        )
        more = f" (+{len(violations) - 5} more)" if len(violations) > 5 else ""
        super().__init__(f"{target}: {shown}{more}")


@lru_cache(maxsize=1)
def registry() -> SchemaRegistry:
    return SchemaRegistry.load()


def violations(file_name: str, definition: str | None, value: Any) -> list[Violation]:
    validator = registry().validator(file_name, definition)
    errors = sorted(validator.iter_errors(value), key=lambda error: [str(p) for p in error.absolute_path])
    return [Violation(tuple(error.absolute_path), _short(error.message)) for error in errors]


def validate(file_name: str, definition: str | None, value: Any) -> None:
    """Raise :class:`ContractViolation` unless ``value`` satisfies ``file_name`` (``#/$defs/definition``)."""
    found = violations(file_name, definition, value)
    if found:
        raise ContractViolation(f"{file_name}{'#' + definition if definition else ''}", found)


def _short(message: str) -> str:
    return message if len(message) <= 200 else message[:197] + "..."
