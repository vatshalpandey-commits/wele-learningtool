"""Checks on a settings value that a JSON Schema cannot express.

``PATCH /api/v1/settings`` first validates the body against ``SettingsPatch`` in api.schema.json
(types, ranges, patterns, no unknown keys). Rules that need the file system or other settings go
here, registered per key by the prompt that builds the feature, for example the watch folder must
exist and sit outside OneDrive, or the archive folder must be writable.
No other rules apply yet.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from wele.api.state import ApiState

SettingValidator = Callable[[Any, ApiState], None]
_VALIDATORS: dict[str, SettingValidator] = {}


def register_setting_validator(key: str, validator: SettingValidator) -> None:
    """``validator(value, state)`` raises ``ValueError("why")`` when the new value is not acceptable."""
    _VALIDATORS[key] = validator


def clear_setting_validators() -> None:
    """For tests."""
    _VALIDATORS.clear()


def run_setting_validators(patch: dict[str, Any], state: ApiState) -> list[dict[str, Any]]:
    """Every problem found, as ``{"loc": [key], "msg": why}`` entries."""
    problems: list[dict[str, Any]] = []
    for key, value in patch.items():
        validator = _VALIDATORS.get(key)
        if validator is None:
            continue
        try:
            validator(value, state)
        except ValueError as error:
            problems.append({"loc": [key], "msg": str(error)})
    return problems
