"""Contract types (I6), generated from the JSON Schemas in ``specs/``.

    from wele.contracts import api, common, stage_artifacts, vector_record, bundle

    api.Health, api.Settings, api.SettingsPatch, api.Job, ...      (api.schema.json)
    common.Uuid, common.Stage, common.VideoStatus, ...             (common.schema.json)
    stage_artifacts.StageArtifact, stage_artifacts.Probe, ...      (stage_artifacts.schema.json)
    vector_record.VectorRecord, vector_record.Payload              (vector_record.schema.json)
    bundle.BundleManifest                                          (bundle.schema.json)

The modules live in ``_generated/`` and are never edited by hand: change the schema, then run
``wele contracts generate``. ``wele.contracts.validate`` checks plain values against the schemas.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # ADR-0027: let the type checker see the lazily imported modules
    from wele.contracts._generated import api_schema as api  # noqa: F401
    from wele.contracts._generated import bundle_schema as bundle  # noqa: F401
    from wele.contracts._generated import common_schema as common  # noqa: F401
    from wele.contracts._generated import stage_artifacts_schema as stage_artifacts  # noqa: F401
    from wele.contracts._generated import vector_record_schema as vector_record  # noqa: F401

_MODULES = {
    "api": "api_schema",
    "common": "common_schema",
    "stage_artifacts": "stage_artifacts_schema",
    "vector_record": "vector_record_schema",
    "bundle": "bundle_schema",
}

__all__ = sorted(_MODULES)


def __getattr__(name: str) -> ModuleType:
    if name in _MODULES:
        module = importlib.import_module(f"wele.contracts._generated.{_MODULES[name]}")
        globals()[name] = module
        return module
    raise AttributeError(f"module 'wele.contracts' has no attribute {name!r}")
