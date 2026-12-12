"""Configuration (AD-08): one ``.env`` file at the repo root, loaded with pydantic-settings.

Every key is ``WELE_<FIELD NAME>``. Invalid values stop the process at start with a message that
names the key, the value and the reason (:class:`ConfigError`). Runtime choices such as the
foreign-model policy or the storage budget are *not* here: they live in the Settings page
(``app_settings`` table).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from pydantic import BeforeValidator, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from wele.registry import default_model_id

ENV_PREFIX = "WELE_"
ENV_FILE_VAR = "WELE_ENV_FILE"

# Documented Windows defaults for tools installed outside the repo (runbook sections 2 and 5).
DEFAULT_QDRANT_EXE = r"C:\dev\tools\qdrant\qdrant.exe"
DEFAULT_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


class ConfigError(Exception):
    """The configuration is invalid. ``problems`` lists one readable line per bad key."""

    def __init__(self, problems: list[str], *, source: str | None = None) -> None:
        self.problems = problems
        self.source = source
        lines = [f"Invalid WeLe configuration ({len(problems)} problem{'s' if len(problems) != 1 else ''}):"]
        lines += [f"  - {problem}" for problem in problems]
        lines.append(
            f"Fix the value in {source or 'the environment'} (every key is listed in .env.example)."
        )
        super().__init__("\n".join(lines))


# Repo root and OneDrive --------------------------------------------------------------------------------

def find_repo_root() -> Path:
    """The folder that holds ``app/backend/pyproject.toml`` (and ``.env``); the cwd if not found."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "app" / "backend" / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


_ONEDRIVE_ENV_VARS = ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")


def _norm(path: Path | str) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _is_within(path: Path, root: Path) -> bool:
    child, parent = _norm(path), _norm(root)
    return child == parent or child.startswith(parent.rstrip("\\/") + os.sep)


def is_inside_onedrive(path: str | Path) -> bool:
    """True if ``path`` sits in a OneDrive folder (R6, R22).

    Checks the path (and what it resolves to) for a ``OneDrive`` or ``OneDrive - <name>`` folder,
    and for the OneDrive folders that Windows publishes in the environment.
    """
    candidates = [Path(path)]
    try:
        candidates.append(Path(path).resolve())
    except OSError:
        pass
    roots = [Path(value) for name in _ONEDRIVE_ENV_VARS if (value := os.environ.get(name))]
    for candidate in candidates:
        for part in (p.casefold() for p in candidate.parts[1:]):
            if part == "onedrive" or part.startswith(("onedrive - ", "onedrive-")):
                return True
        if any(_is_within(candidate, root) for root in roots):
            return True
    return False


# Field types --------------------------------------------------------------------------------------------

def _split_csv(value: Any) -> Any:
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


Fractions3 = Annotated[tuple[float, float, float], NoDecode, BeforeValidator(_split_csv)]
Seconds3 = Annotated[tuple[int, int, int], NoDecode, BeforeValidator(_split_csv)]
Fraction = Annotated[float, Field(ge=0.0, le=1.0)]
PositiveFloat = Annotated[float, Field(gt=0.0)]
PositiveInt = Annotated[int, Field(gt=0)]


class Settings(BaseSettings):
    """Everything ``.env`` can set. Defaults are the documented values (WF-01 ... WF-06, runbook)."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_ignore_empty=True,  # `WELE_TEST_MEDIA_DIR=` means "not set"
        protected_namespaces=(),  # we have model_* fields
        frozen=True,
        validate_default=True,
    )

    # --- Locations and services -------------------------------------------------------------------------
    data_root: Path = Path("local-storage")  # replaced by <repo root>/local-storage when not set
    api_port: Annotated[int, Field(ge=1, le=65535)] = 8000
    token_file: Path | None = None  # the session token; %LOCALAPPDATA%\\WeLe\\api.token when not set (ADR-0017)
    qdrant_url: str = "http://127.0.0.1:6333"
    ollama_url: str = "http://127.0.0.1:11434"
    qdrant_exe: Path = Path(DEFAULT_QDRANT_EXE)
    tesseract_path: Path | None = Path(DEFAULT_TESSERACT_PATH)
    ffmpeg_path: Path | None = None  # taken from PATH when not set
    ffprobe_path: Path | None = None
    ytdlp_path: Path | None = None

    # --- Models: one ID per registry entry (change only after a bake-off swap recorded in an ADR) ---------
    model_vad_silero: str = default_model_id("vad.silero")
    model_lid_whisper_large_v3: str = default_model_id("lid.whisper-large-v3")
    model_asr_whisper_large_v3: str = default_model_id("asr.whisper-large-v3")
    model_asr_whisper_voice: str = default_model_id("asr.whisper-voice")
    model_asr_indicconformer_600m: str = default_model_id("asr.indicconformer-600m")
    model_ocr_surya: str = default_model_id("ocr.surya")
    model_ocr_tesseract: str = default_model_id("ocr.tesseract")
    model_vlm_qwen3_5_9b: str = default_model_id("vlm.qwen3.5-9b")
    model_vlm_qwen3_6_35b_a3b: str = default_model_id("vlm.qwen3.6-35b-a3b")
    model_mt_indictrans2_indic_en: str = default_model_id("mt.indictrans2-indic-en")
    model_mt_indictrans2_en_indic: str = default_model_id("mt.indictrans2-en-indic")
    model_mt_indictrans2_indic_indic: str = default_model_id("mt.indictrans2-indic-indic")
    model_embed_bge_m3: str = default_model_id("embed.bge-m3")
    model_query_lid_indiclid: str = default_model_id("query_lid.indiclid")
    model_rerank_bge_reranker_v2_m3: str = default_model_id("rerank.bge-reranker-v2-m3")

    # --- Development ------------------------------------------------------------------------------------
    # 1: a stage that is not implemented yet is recorded as `skipped` instead of failing the job.
    # Off: every ingest stage is built, so a missing stage is an error again.
    dev_allow_missing_stages: bool = False
    test_media_dir: Path | None = None  # media for the integration tests; they skip when it is not set

    # --- Frame candidates, gating (I1) and near-duplicates (I9): WF-02 section 6 -------------------------
    frame_interval_s: PositiveFloat = 2.0
    gate_phash_max_distance: Annotated[int, Field(ge=0, le=64)] = 6
    gate_ssim_duplicate: Fraction = 0.92
    gate_ssim_build_min: Fraction = 0.80
    gate_build_max_changed_blocks: Fraction = 0.20
    gate_build_min_additive: Fraction = 0.80  # ADR-0014: the changed blocks were blank in K
    gate_duplicate_max_changed_blocks: Fraction = 0.01  # ADR-0014: more than this must be additive
    gate_stability_ssim: Fraction = 0.90
    gate_force_interval_s: PositiveFloat = 30.0
    gate_max_frames_per_hour: PositiveInt = 240
    neardup_min_coverage: Fraction = 0.80  # the similarity itself is the runtime setting near_duplicate_threshold

    # --- OCR: WF-02 section 4 ---------------------------------------------------------------------------
    ocr_min_chars: PositiveInt = 3
    ocr_mixed_script_share: Fraction = 0.20
    ocr_malayalam_crosscheck_share: Fraction = 0.30
    ocr_low_confidence: Fraction = 0.6

    # --- Speech detection, language ID and ASR guards: WF-03 sections 2, 3 and 5 -------------------------
    vad_threshold: Fraction = 0.5
    vad_min_speech_ms: PositiveInt = 250
    vad_min_silence_ms: PositiveInt = 400
    vad_padding_ms: Annotated[int, Field(ge=0)] = 200
    asr_chunk_max_s: PositiveFloat = 15.0
    asr_chunk_split_min_s: PositiveFloat = 8.0
    asr_chunk_merge_gap_s: PositiveFloat = 1.0
    lid_confident_min: Fraction = 0.6
    lid_mixed_min: Fraction = 0.3
    lid_smoothing_weights: Fractions3 = (0.25, 0.5, 0.25)
    lid_short_chunk_s: PositiveFloat = 1.5
    asr_repeat_ngram_max: PositiveInt = 4
    asr_no_speech_prob_max: Fraction = 0.6
    asr_avg_logprob_min: Annotated[float, Field(le=0.0)] = -1.0
    asr_script_mismatch_confidence: Fraction = 0.2

    # --- Chunking: WF-01 section 6 ----------------------------------------------------------------------
    chunk_target_s: PositiveFloat = 30.0
    chunk_min_s: PositiveFloat = 8.0
    chunk_max_s: PositiveFloat = 60.0
    chunk_max_chars: PositiveInt = 1200
    chunk_slide_break_window_s: PositiveFloat = 5.0
    chunk_pause_break_s: PositiveFloat = 0.6
    chunk_max_silence_s: PositiveFloat = 20.0
    chunk_language_share_min: Fraction = 0.80
    spoken_context_window_s: PositiveFloat = 60.0
    spoken_context_max_chars: PositiveInt = 1200

    # --- Translation checks: WF-05 section 5 ------------------------------------------------------------
    mt_length_ratio_min: PositiveFloat = 0.3
    mt_length_ratio_max: PositiveFloat = 3.0

    # --- Question answering: WF-04 sections 4 to 6 ------------------------------------------------------
    qa_evidence_token_budget: PositiveInt = 6000
    qa_point_window_s: PositiveFloat = 15.0
    qa_top_k_point: PositiveInt = 8
    qa_top_k_general: PositiveInt = 12
    qa_top_k_library: PositiveInt = 20
    qa_library_max_per_video: PositiveInt = 3
    qa_rerank_candidates: PositiveInt = 40
    qa_map_reduce_window_s: PositiveFloat = 300.0
    qa_max_images: PositiveInt = 2
    qa_image_max_side_px: PositiveInt = 1600
    qa_temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 0.2
    qa_num_ctx: PositiveInt = 16384

    # --- Jobs and the GPU lease: WF-06 sections 2 to 4 --------------------------------------------------
    job_lease_ttl_s: PositiveInt = 60
    job_heartbeat_s: PositiveInt = 10
    worker_poll_interval_s: PositiveFloat = 1.0
    gpu_lease_ttl_s: PositiveInt = 30
    gpu_lease_timeout_api_s: PositiveInt = 45
    gpu_lease_timeout_worker_s: PositiveInt = 600
    retry_backoff_s: Seconds3 = (30, 120, 600)

    # ----------------------------------------------------------------------------------------------------
    @model_validator(mode="before")
    @classmethod
    def _default_data_root(cls, data: Any) -> Any:
        # The default depends on where the repo is, so it is filled in here and still validated below.
        if isinstance(data, dict) and not data.get("data_root"):
            data = {**data, "data_root": str(find_repo_root() / "local-storage")}
        return data

    @field_validator("data_root")
    @classmethod
    def _check_data_root(cls, value: Path) -> Path:
        if not value.is_absolute():
            value = find_repo_root() / value
        value = Path(os.path.abspath(value))
        if is_inside_onedrive(value):
            raise ValueError(
                f"{value} is inside a OneDrive folder. OneDrive sync can corrupt the SQLite database and "
                "media files (R6). Use a folder outside OneDrive, for example <repo>/local-storage"
            )
        if value.exists() and not value.is_dir():
            raise ValueError(f"{value} exists and is not a folder")
        return value

    @field_validator("qdrant_url", "ollama_url")
    @classmethod
    def _check_service_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("must be an http(s) URL with a host, for example http://127.0.0.1:6333")
        return value.rstrip("/")

    @field_validator("*", mode="after")
    @classmethod
    def _no_blank_models(cls, value: Any, info: Any) -> Any:
        if info.field_name.startswith("model_") and isinstance(value, str) and not value.strip():
            raise ValueError("a model ID cannot be blank")
        return value

    @model_validator(mode="after")
    def _check_relations(self) -> Settings:
        problems: list[str] = []
        if not self.gate_ssim_build_min < self.gate_ssim_duplicate:
            problems.append("gate_ssim_build_min must be lower than gate_ssim_duplicate")
        if not self.chunk_min_s <= self.chunk_target_s <= self.chunk_max_s:
            problems.append("chunk_min_s <= chunk_target_s <= chunk_max_s must hold")
        if not self.asr_chunk_split_min_s < self.asr_chunk_max_s:
            problems.append("asr_chunk_split_min_s must be lower than asr_chunk_max_s")
        if not self.lid_mixed_min <= self.lid_confident_min:
            problems.append("lid_mixed_min must not exceed lid_confident_min")
        if not self.mt_length_ratio_min < 1.0 < self.mt_length_ratio_max:
            problems.append("mt_length_ratio_min must be below 1 and mt_length_ratio_max above 1")
        if self.job_heartbeat_s * 2 > self.job_lease_ttl_s:
            problems.append("job_heartbeat_s must be at most half of job_lease_ttl_s")
        if self.gpu_lease_ttl_s < 6:
            problems.append("gpu_lease_ttl_s must be at least 6 so the holder can renew in time")
        if abs(sum(self.lid_smoothing_weights) - 1.0) > 1e-6:
            problems.append("lid_smoothing_weights must sum to 1")
        if problems:
            raise ValueError("; ".join(problems))
        return self


def env_name(field_name: str) -> str:
    return ENV_PREFIX + field_name.upper()


def all_env_names() -> list[str]:
    return [env_name(name) for name in Settings.model_fields]


def resolve_env_file() -> Path | None:
    """``WELE_ENV_FILE`` if set, else ``<repo root>/.env`` when it exists."""
    explicit = os.environ.get(ENV_FILE_VAR)
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ConfigError([f"{ENV_FILE_VAR} points to {path}, which is not a file"])
        return path
    default = find_repo_root() / ".env"
    return default if default.is_file() else None


def _unknown_keys(env_file: Path) -> list[str]:
    from dotenv import dotenv_values

    known = set(all_env_names()) | {ENV_FILE_VAR}
    return sorted(
        key for key in dotenv_values(env_file) if key.upper().startswith(ENV_PREFIX) and key.upper() not in known
    )


_AUTO = "auto"


def load_settings(env_file: str | Path | None = _AUTO, **overrides: Any) -> Settings:
    """Load and validate the configuration, or raise :class:`ConfigError`.

    ``env_file="auto"`` uses ``WELE_ENV_FILE`` or ``<repo root>/.env``; ``None`` reads the environment only.
    ``overrides`` are field values and win over everything else (tests use them).
    """
    path = resolve_env_file() if env_file == _AUTO else (Path(env_file) if env_file else None)
    source = str(path) if path else None
    if path is not None:
        unknown = _unknown_keys(path)
        if unknown:
            raise ConfigError(
                [f"{key} is not a WeLe setting (typo? see .env.example)" for key in unknown], source=source
            )
    try:
        return Settings(_env_file=path, **overrides)  # type: ignore[call-arg]  # pydantic-settings' init argument
    except ValidationError as error:
        raise ConfigError(_describe(error), source=source) from None


def _describe(error: ValidationError) -> list[str]:
    problems: list[str] = []
    for item in error.errors(include_url=False, include_context=False):
        location = item["loc"]
        key = env_name(str(location[0])) if location else "configuration"
        message = item["msg"].removeprefix("Value error, ")
        value = item.get("input")
        shown = f" = {value!r}" if location and value is not None and not isinstance(value, dict) else ""
        problems.append(f"{key}{shown}: {message}")
    return problems


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
