"""Model registry (I5).

The approved stack from SQLITE_METADATA_SCHEMA ("Initial models"), the source of:

* the ``WELE_MODEL_*`` configuration keys (one per entry);
* the seed rows of the ``models`` table (revision ``unresolved`` until first load);
* the work list of ``wele setup models``.

Each entry says how its files arrive (``source``). Later prompts register a download hook
(:func:`register_download_hook`) for the entries that need more than the generic
Hugging Face or Ollama download, so ``wele setup models`` covers the whole stack.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from wele.timeutil import utc_now_iso

ModelRole = Literal["vad", "lid", "asr", "ocr", "vlm", "mt", "embed", "query_lid", "rerank"]
Provider = Literal["ctranslate2", "transformers", "ollama", "tesseract", "onnx", "other"]
# How the files arrive:
#   huggingface  generic ``huggingface_hub`` download
#   ollama       generic Ollama pull
#   bundled      ships inside a Python package, so there is nothing to download
#   system       installed on the PC by the user (runbook section 2)
#   custom       needs a download hook that a later prompt registers
Source = Literal["huggingface", "ollama", "bundled", "system", "custom"]

UNRESOLVED_REVISION = "unresolved"

GB = 1_000_000_000
MB = 1_000_000

# Big redundant files in some repos that the stack never reads.
_HF_SKIP_ALTERNATE_WEIGHTS = (
    "onnx/*",
    "imgs/*",
    "*.onnx_data",
    "flax_model*",
    "tf_model*",
    "rust_model*",
    "*.msgpack",
    "*.h5",
)


@dataclass(frozen=True)
class ModelSpec:
    model_key: str
    role: ModelRole
    provider: Provider
    model_id: str  # the default upstream identifier; ``WELE_MODEL_<KEY>`` overrides it
    source: Source
    precision: str | None = None
    optional: bool = False
    gated: bool = False
    # Rough download size from LOCALHOST_RUNBOOK section 4, for planning when the real size is unknown.
    approx_size_bytes: int | None = None
    hf_ignore_patterns: tuple[str, ...] = ()
    hook_module: str | None = None  # the prompt that supplies the download hook for ``custom``/``bundled``
    note: str = ""

    @property
    def settings_field(self) -> str:
        return settings_field_name(self.model_key)

    @property
    def env_name(self) -> str:
        return "WELE_" + self.settings_field.upper()


def settings_field_name(model_key: str) -> str:
    """``asr.indicconformer-600m`` -> ``model_asr_indicconformer_600m``."""
    return "model_" + re.sub(r"[^a-z0-9]+", "_", model_key.lower()).strip("_")


REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        "vad.silero", "vad", "onnx", "Silero VAD", "bundled",
        approx_size_bytes=10 * MB, hook_module="speech",
        note="Bundled with its Python package (added with the speech module).",
    ),
    ModelSpec(
        "lid.whisper-large-v3", "lid", "ctranslate2", "Systran/faster-whisper-large-v3", "huggingface",
        precision="float16", approx_size_bytes=3_100 * MB,
        note="Language detection only. Shares its files with asr.whisper-large-v3.",
    ),
    ModelSpec(
        "asr.whisper-large-v3", "asr", "ctranslate2", "Systran/faster-whisper-large-v3", "huggingface",
        precision="float16", approx_size_bytes=3_100 * MB,
    ),
    ModelSpec(
        "asr.whisper-voice", "asr", "ctranslate2", "Systran/faster-whisper-small", "huggingface",
        precision="int8", approx_size_bytes=500 * MB,
        note="Voice questions on the CPU, and their language detection. small, not medium: medium missed 3 s (ADR-0013).",
    ),
    ModelSpec(
        "asr.indicconformer-600m", "asr", "transformers", "ai4bharat/indic-conformer-600m-multilingual",
        "huggingface", gated=True, approx_size_bytes=2_500 * MB,
        note="Gated on Hugging Face: accept the terms and set HF_TOKEN for the download.",
    ),
    ModelSpec(
        "ocr.surya", "ocr", "other", "Surya", "custom",
        approx_size_bytes=2_000 * MB, hook_module="visual analysis",
        note="Surya fetches its own model files; the hook comes with the visual-analysis module.",
    ),
    ModelSpec(
        "ocr.tesseract", "ocr", "tesseract", "Tesseract 5 with mal, tam, hin, eng", "system",
        note="Installed with Tesseract (runbook section 2). `wele doctor` checks the language packs.",
    ),
    ModelSpec(
        "vlm.qwen3.5-9b", "vlm", "ollama", "qwen3.5:9b", "ollama",
        approx_size_bytes=6_600 * MB,
    ),
    ModelSpec(
        "vlm.qwen3.6-35b-a3b", "vlm", "ollama", "qwen3.6:35b-a3b-coding", "ollama",
        optional=True, approx_size_bytes=23_000 * MB,
        note="Optional deep mode. Skipped unless --include-optional (already installed on this PC).",
    ),
    ModelSpec(
        "mt.indictrans2-indic-en", "mt", "transformers", "ai4bharat/indictrans2-indic-en-1B", "huggingface",
        precision="float16", approx_size_bytes=4_000 * MB,
        hf_ignore_patterns=_HF_SKIP_ALTERNATE_WEIGHTS,
    ),
    ModelSpec(
        "mt.indictrans2-en-indic", "mt", "transformers", "ai4bharat/indictrans2-en-indic-1B", "huggingface",
        precision="float16", approx_size_bytes=4_000 * MB,
        hf_ignore_patterns=_HF_SKIP_ALTERNATE_WEIGHTS,
    ),
    ModelSpec(
        "mt.indictrans2-indic-indic", "mt", "transformers", "ai4bharat/indictrans2-indic-indic-1B",
        "huggingface", precision="float16", approx_size_bytes=4_000 * MB,
        hf_ignore_patterns=_HF_SKIP_ALTERNATE_WEIGHTS,
    ),
    ModelSpec(
        "embed.bge-m3", "embed", "transformers", "BAAI/bge-m3", "huggingface",
        precision="float16", approx_size_bytes=2_300 * MB,
        hf_ignore_patterns=_HF_SKIP_ALTERNATE_WEIGHTS,
    ),
    ModelSpec(
        "query_lid.indiclid", "query_lid", "other", "AI4Bharat IndicLID", "custom",
        approx_size_bytes=1_500 * MB, hook_module="multilingual",
        note="Questions typed in Latin letters (I14). Downloaded from AI4Bharat's GitHub release by its own hook.",
    ),
    ModelSpec(
        "rerank.bge-reranker-v2-m3", "rerank", "transformers", "BAAI/bge-reranker-v2-m3", "huggingface",
        approx_size_bytes=2_300 * MB, hf_ignore_patterns=_HF_SKIP_ALTERNATE_WEIGHTS,
    ),
)

_BY_KEY = {spec.model_key: spec for spec in REGISTRY}


def get_spec(model_key: str) -> ModelSpec:
    try:
        return _BY_KEY[model_key]
    except KeyError:
        raise KeyError(f"Unknown model key {model_key!r}. Known keys: {', '.join(_BY_KEY)}") from None


def default_model_id(model_key: str) -> str:
    return get_spec(model_key).model_id


def effective_model_id(spec: ModelSpec, settings: Any | None = None) -> str:
    """The model ID in force: the ``WELE_MODEL_*`` setting if present, else the registry default."""
    if settings is not None:
        value = getattr(settings, spec.settings_field, None)
        if value:
            return str(value)
    return spec.model_id


def model_ref(model_key: str, revision: str) -> str:
    """A model ref is ``<model_key>@<first 12 characters of revision>``."""
    return f"{model_key}@{revision[:12]}"


# Download hooks -----------------------------------------------------------------------------------------

DownloadHook = Callable[..., Any]
_DOWNLOAD_HOOKS: dict[str, DownloadHook] = {}


def register_download_hook(model_key: str, hook: DownloadHook) -> None:
    """Register how ``wele setup models`` fetches ``model_key``. Replaces the generic download.

    The hook receives a ``wele.setup_models.DownloadContext`` and returns a
    ``wele.setup_models.DownloadOutcome``. Each later prompt calls this for the models it adds.
    It runs on every ``wele setup models`` (never in ``--dry-run``), so it must be safe to run again.
    """
    get_spec(model_key)  # fail early on a typo
    _DOWNLOAD_HOOKS[model_key] = hook


def get_download_hook(model_key: str) -> DownloadHook | None:
    return _DOWNLOAD_HOOKS.get(model_key)


def clear_download_hooks() -> None:
    """For tests."""
    _DOWNLOAD_HOOKS.clear()


# The modules that register download hooks, one per prompt that adds models to the stack.
HOOK_MODULES: tuple[str, ...] = ("wele.asr.setup_hook", "wele.vision.setup_hook", "wele.qa.setup_hook")


def load_download_hooks() -> None:
    """Register every built-in download hook (``wele setup models`` and ``wele doctor`` call this). Safe to repeat."""
    import importlib

    for name in HOOK_MODULES:
        importlib.import_module(name).register_hooks()


# The `models` table --------------------------------------------------------------------------------------

def sync_models_table(conn: sqlite3.Connection, settings: Any | None = None) -> dict[str, int]:
    """Make the ``models`` table match the registry. Safe to run on every start.

    Missing entries are inserted with revision ``unresolved``. An entry whose model ID changed (a
    ``WELE_MODEL_*`` override after a bake-off swap) gets the new ID and goes back to ``unresolved``,
    because the old revision no longer describes it. Resolved revisions are otherwise left alone.
    """
    counts = {"inserted": 0, "updated": 0}
    now = utc_now_iso()
    for spec in REGISTRY:
        model_id = effective_model_id(spec, settings)
        row = conn.execute(
            "SELECT model_id FROM models WHERE model_key = ?", (spec.model_key,)
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO models (model_key, role, provider, model_id, revision, precision, params,"
                " active, registered_at) VALUES (?, ?, ?, ?, ?, ?, '{}', 1, ?)",
                (spec.model_key, spec.role, spec.provider, model_id, UNRESOLVED_REVISION, spec.precision, now),
            )
            counts["inserted"] += 1
        elif row["model_id"] != model_id:
            conn.execute(
                "UPDATE models SET model_id = ?, revision = ? WHERE model_key = ?",
                (model_id, UNRESOLVED_REVISION, spec.model_key),
            )
            counts["updated"] += 1
    return counts


def record_revision(conn: sqlite3.Connection, model_key: str, revision: str) -> None:
    """Record the resolved revision of a model (Hugging Face commit, Ollama digest, or file SHA-256)."""
    conn.execute("UPDATE models SET revision = ? WHERE model_key = ?", (revision, model_key))
