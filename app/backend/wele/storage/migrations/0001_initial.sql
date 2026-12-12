-- 0001_initial: every table, CHECK, index and partial unique index in
-- specs/data-contracts/SQLITE_METADATA_SCHEMA.md, including the I9-I23 and Phase 4 amendments.
--
-- Conventions (from the schema doc): IDs are lowercase hyphenated UUID text; timestamps are
-- ISO-8601 UTC text with milliseconds; booleans are INTEGER 0/1; JSON columns are TEXT with a
-- json_valid() CHECK; enums are TEXT with a CHECK listing the allowed values. A CHECK that
-- evaluates to NULL passes, so nullable columns need no extra IS NULL clause.
--
-- Choices where the doc is silent:
--   * Timestamps that are always known get NOT NULL DEFAULT (now), so an insert may omit them.
--   * intakes.video_id and job_stages.artifact_id are ON DELETE SET NULL: deleting a video (WF-08 1)
--     or a superseded artifact must not fail on a history row that points at it.
--   * jobs.video_id and jobs.intake_id are nullable foreign keys with no extra CHECK. The doc says
--     "NULL only for youtube_fetch", but model_setup, backup, bundle and storage jobs have no single
--     video either (ADR-0012, API Job schema), so enforcing it here would block those job types.

-- ---------------------------------------------------------------------------------------------
-- videos: the library
-- ---------------------------------------------------------------------------------------------
CREATE TABLE videos (
    video_id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL UNIQUE
        CHECK (length(sha256) = 64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
    source_type TEXT NOT NULL CHECK (source_type IN ('upload', 'youtube')),
    original_filename TEXT NOT NULL,
    title TEXT NOT NULL,
    source_url TEXT,
    youtube_id TEXT UNIQUE,
    size_bytes INTEGER NOT NULL,
    duration_s REAL,
    container TEXT,
    video_codec TEXT,
    audio_codec TEXT,
    width INTEGER,
    height INTEGER,
    fps REAL,
    has_audio INTEGER CHECK (has_audio IN (0, 1)),
    playback_strategy TEXT CHECK (playback_strategy IN ('original', 'remux', 'transcode')),
    original_path TEXT NOT NULL,
    original_location TEXT NOT NULL DEFAULT 'local' CHECK (original_location IN ('local', 'archive')),
    original_archived_at TEXT,
    playback_path TEXT,
    audio_path TEXT,
    poster_path TEXT,
    primary_language TEXT CHECK (primary_language IN ('en', 'hi', 'ta', 'ml', 'mixed')),
    language_shares TEXT CHECK (json_valid(language_shares)),
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'extracting', 'transcribing', 'analyzing_frames', 'indexing', 'ready', 'failed')),
    progress REAL NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 1),
    last_error_code TEXT,
    last_error_message TEXT,
    pipeline_version TEXT,
    segment_count INTEGER NOT NULL DEFAULT 0,
    frame_count INTEGER NOT NULL DEFAULT 0,
    record_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    ready_at TEXT
);
CREATE INDEX ix_videos_status ON videos (status);
CREATE INDEX ix_videos_created_at ON videos (created_at);

-- ---------------------------------------------------------------------------------------------
-- intakes: uploads and YouTube fetches before registration
-- ---------------------------------------------------------------------------------------------
CREATE TABLE intakes (
    intake_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL CHECK (source_type IN ('upload', 'youtube', 'bundle', 'watch_folder')),
    original_filename TEXT,
    source_url TEXT,
    youtube_id TEXT,
    declared_size_bytes INTEGER,
    mime_type TEXT,
    chunk_size_bytes INTEGER NOT NULL DEFAULT 16777216,
    bytes_received INTEGER NOT NULL DEFAULT 0,
    staging_path TEXT NOT NULL,
    sha256 TEXT,
    state TEXT NOT NULL
        CHECK (state IN ('receiving', 'downloading', 'verifying', 'registered', 'duplicate', 'aborted', 'expired', 'failed')),
    video_id TEXT REFERENCES videos (video_id) ON DELETE SET NULL,
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    expires_at TEXT
);

-- ---------------------------------------------------------------------------------------------
-- jobs: queue, lease, retries
-- ---------------------------------------------------------------------------------------------
CREATE TABLE jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL
        CHECK (job_type IN ('youtube_fetch', 'ingest', 'rerun_stage', 'reindex', 'translate_transcript',
                            'bundle_export', 'bundle_import', 'storage_reclaim', 'model_setup', 'backup')),
    video_id TEXT REFERENCES videos (video_id) ON DELETE CASCADE,
    intake_id TEXT REFERENCES intakes (intake_id),
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'awaiting_input', 'succeeded', 'failed', 'cancelled')),
    priority INTEGER NOT NULL DEFAULT 100,
    from_stage TEXT
        CHECK (from_stage IN ('download', 'probe', 'playback_proxy', 'audio_extract', 'frame_candidates',
                              'frame_gating', 'vad_lid', 'asr', 'ocr', 'visual_description', 'pivot_translation',
                              'chunking', 'embedding', 'vector_upsert', 'chaptering', 'translate_transcript',
                              'bundle_export', 'bundle_import', 'model_download', 'backup')),
    current_stage TEXT
        CHECK (current_stage IN ('download', 'probe', 'playback_proxy', 'audio_extract', 'frame_candidates',
                                 'frame_gating', 'vad_lid', 'asr', 'ocr', 'visual_description', 'pivot_translation',
                                 'chunking', 'embedding', 'vector_upsert', 'chaptering', 'translate_transcript',
                                 'bundle_export', 'bundle_import', 'model_download', 'backup')),
    attempt INTEGER NOT NULL DEFAULT 1,
    max_auto_attempts INTEGER NOT NULL DEFAULT 3,
    params TEXT CHECK (json_valid(params)),
    lease_owner TEXT,
    lease_expires_at TEXT,
    heartbeat_at TEXT,
    error_code TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    started_at TEXT,
    finished_at TEXT
);
-- Dequeue: highest priority first, then oldest.
CREATE INDEX ix_jobs_dequeue ON jobs (status, priority DESC, created_at);
CREATE INDEX ix_jobs_video ON jobs (video_id);
-- One active processing job per video (I9: awaiting_input counts as active).
CREATE UNIQUE INDEX ux_jobs_one_active_per_video ON jobs (video_id)
    WHERE status IN ('queued', 'running', 'awaiting_input')
      AND job_type IN ('ingest', 'rerun_stage', 'reindex');

-- ---------------------------------------------------------------------------------------------
-- stage_artifacts: artifact index (I5)
-- ---------------------------------------------------------------------------------------------
CREATE TABLE stage_artifacts (
    artifact_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos (video_id) ON DELETE CASCADE,
    artifact_type TEXT NOT NULL
        CHECK (artifact_type IN ('probe', 'vad_lid', 'asr_segments', 'asr_corrections', 'frames', 'ocr',
                                 'visual_descriptions', 'pivot', 'records', 'chapters', 'transcript_translation',
                                 'manifest')),
    variant TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER,
    schema_version TEXT,
    model_ref TEXT,
    params_hash TEXT NOT NULL,
    inputs TEXT CHECK (json_valid(inputs)),
    is_current INTEGER NOT NULL DEFAULT 0 CHECK (is_current IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE UNIQUE INDEX ux_stage_artifacts_current ON stage_artifacts (video_id, artifact_type, variant)
    WHERE is_current = 1;

-- ---------------------------------------------------------------------------------------------
-- job_stages: checkpoints and I8 telemetry
-- ---------------------------------------------------------------------------------------------
CREATE TABLE job_stages (
    stage_run_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs (job_id) ON DELETE CASCADE,
    video_id TEXT,
    stage TEXT NOT NULL
        CHECK (stage IN ('download', 'probe', 'playback_proxy', 'audio_extract', 'frame_candidates',
                         'frame_gating', 'vad_lid', 'asr', 'ocr', 'visual_description', 'pivot_translation',
                         'chunking', 'embedding', 'vector_upsert', 'chaptering', 'translate_transcript',
                         'bundle_export', 'bundle_import', 'model_download', 'backup')),
    attempt INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed', 'skipped')),
    items_total INTEGER,
    items_done INTEGER,
    artifact_id TEXT REFERENCES stage_artifacts (artifact_id) ON DELETE SET NULL,
    model_ref TEXT,
    started_at TEXT,
    finished_at TEXT,
    duration_ms INTEGER,
    lease_wait_ms INTEGER NOT NULL DEFAULT 0,
    peak_vram_mb INTEGER,
    gpu_temp_max_c REAL,
    gpu_throttled INTEGER NOT NULL DEFAULT 0 CHECK (gpu_throttled IN (0, 1)),
    throttle_reasons TEXT,
    error_code TEXT,
    error_message TEXT,
    UNIQUE (job_id, stage, attempt)
);

-- ---------------------------------------------------------------------------------------------
-- job_events: SSE feed and error log
-- ---------------------------------------------------------------------------------------------
CREATE TABLE job_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT,
    video_id TEXT,
    intake_id TEXT,
    turn_id TEXT,
    stage TEXT,
    level TEXT NOT NULL CHECK (level IN ('debug', 'info', 'warning', 'error')),
    event_type TEXT NOT NULL
        CHECK (event_type IN ('status_changed', 'stage_started', 'stage_progress', 'stage_finished',
                              'retry_scheduled', 'lease_waiting', 'lease_acquired', 'duplicate_detected',
                              'near_duplicate_detected', 'awaiting_input', 'input_received', 'error',
                              'qa_progress', 'qa_completed', 'qa_failed', 'qa_partial', 'storage_warning')),
    message TEXT,
    data TEXT CHECK (json_valid(data)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX ix_job_events_video ON job_events (video_id, event_id);
CREATE INDEX ix_job_events_job ON job_events (job_id, event_id);
CREATE INDEX ix_job_events_turn ON job_events (turn_id, event_id);

-- ---------------------------------------------------------------------------------------------
-- gpu_lease and gpu_lease_requests (AD-02)
-- ---------------------------------------------------------------------------------------------
CREATE TABLE gpu_lease (
    lease_name TEXT PRIMARY KEY,
    holder_kind TEXT CHECK (holder_kind IN ('worker', 'api')),
    holder_id TEXT,
    purpose TEXT,
    generation INTEGER NOT NULL,
    acquired_at TEXT,
    heartbeat_at TEXT,
    expires_at TEXT
);

CREATE TABLE gpu_lease_requests (
    request_id TEXT PRIMARY KEY,
    requester_kind TEXT NOT NULL CHECK (requester_kind IN ('worker', 'api')),
    requester_id TEXT NOT NULL,
    purpose TEXT NOT NULL,
    priority INTEGER NOT NULL,
    requested_at TEXT NOT NULL,
    granted_at TEXT,
    abandoned_at TEXT
);
-- Requests that are still waiting, in grant order (priority, then request time).
CREATE INDEX ix_gpu_lease_requests_waiting ON gpu_lease_requests (priority DESC, requested_at)
    WHERE granted_at IS NULL AND abandoned_at IS NULL;

-- ---------------------------------------------------------------------------------------------
-- models: model registry (I5)
-- ---------------------------------------------------------------------------------------------
CREATE TABLE models (
    model_key TEXT PRIMARY KEY,
    role TEXT NOT NULL CHECK (role IN ('vad', 'lid', 'asr', 'ocr', 'vlm', 'mt', 'embed', 'query_lid', 'rerank')),
    provider TEXT NOT NULL CHECK (provider IN ('ctranslate2', 'transformers', 'ollama', 'tesseract', 'onnx', 'other')),
    model_id TEXT NOT NULL,
    revision TEXT NOT NULL,
    precision TEXT,
    params TEXT CHECK (json_valid(params)),
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    registered_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    last_used_at TEXT
);

-- ---------------------------------------------------------------------------------------------
-- index_versions: Qdrant collections (I5)
-- ---------------------------------------------------------------------------------------------
CREATE TABLE index_versions (
    index_version INTEGER PRIMARY KEY,
    collection_name TEXT NOT NULL UNIQUE,
    embed_model_ref TEXT NOT NULL,
    vector_config TEXT CHECK (json_valid(vector_config)),
    status TEXT NOT NULL CHECK (status IN ('building', 'active', 'retired', 'failed')),
    point_count INTEGER,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    activated_at TEXT,
    retired_at TEXT
);
-- Only one active collection.
CREATE UNIQUE INDEX ux_index_versions_active ON index_versions (status) WHERE status = 'active';

-- ---------------------------------------------------------------------------------------------
-- qa_turns: answer history (M9)
-- ---------------------------------------------------------------------------------------------
CREATE TABLE qa_turns (
    turn_id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'waiting_gpu', 'retrieving', 'answering', 'translating', 'completed', 'failed')),
    deep_mode INTEGER NOT NULL DEFAULT 0 CHECK (deep_mode IN (0, 1)),
    error_code TEXT,
    scope TEXT NOT NULL CHECK (scope IN ('video', 'library')),
    video_id TEXT REFERENCES videos (video_id) ON DELETE CASCADE,
    question_text TEXT NOT NULL,
    question_mode TEXT NOT NULL CHECK (question_mode IN ('typed', 'voice')),
    question_script TEXT CHECK (question_script IN ('Latn', 'Deva', 'Taml', 'Mlym', 'mixed')),
    question_normalized TEXT,
    question_language TEXT CHECK (question_language IN ('en', 'hi', 'ta', 'ml')),
    answer_language TEXT CHECK (answer_language IN ('en', 'hi', 'ta', 'ml')),
    intent TEXT CHECK (json_valid(intent)),
    answer_text TEXT,
    citations TEXT CHECK (json_valid(citations)),
    model_ref TEXT,
    latency_ms INTEGER,
    lease_wait_ms INTEGER,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    -- A question about one video names it; only library-wide questions have no video.
    CHECK (scope = 'library' OR video_id IS NOT NULL)
);

-- ---------------------------------------------------------------------------------------------
-- network_events (I7)
-- ---------------------------------------------------------------------------------------------
CREATE TABLE network_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    component TEXT NOT NULL,
    destination TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('blocked', 'allowed')),
    reason TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- ---------------------------------------------------------------------------------------------
-- video_fingerprints: near-duplicate detection (I9)
-- ---------------------------------------------------------------------------------------------
CREATE TABLE video_fingerprints (
    video_id TEXT PRIMARY KEY REFERENCES videos (video_id) ON DELETE CASCADE,
    interval_s REAL NOT NULL,
    hashes TEXT NOT NULL,
    duration_s REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- ---------------------------------------------------------------------------------------------
-- storage_usage: disk use per video (I12)
-- ---------------------------------------------------------------------------------------------
CREATE TABLE storage_usage (
    video_id TEXT NOT NULL REFERENCES videos (video_id) ON DELETE CASCADE,
    asset_class TEXT NOT NULL CHECK (asset_class IN ('source', 'playback', 'audio', 'frames', 'artifacts')),
    bytes INTEGER NOT NULL,
    measured_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (video_id, asset_class)
);

-- ---------------------------------------------------------------------------------------------
-- backup_runs: backup history (I22)
-- ---------------------------------------------------------------------------------------------
CREATE TABLE backup_runs (
    run_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs (job_id),
    status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
    backup_folder TEXT NOT NULL,
    set_name TEXT,
    files_total INTEGER,
    bytes_new INTEGER,
    bytes_total INTEGER,
    error_code TEXT,
    started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    finished_at TEXT
);

-- ---------------------------------------------------------------------------------------------
-- app_settings and schema_migrations
-- ---------------------------------------------------------------------------------------------
CREATE TABLE app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL CHECK (json_valid(value)),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

-- ---------------------------------------------------------------------------------------------
-- Seeds
-- ---------------------------------------------------------------------------------------------
-- The one GPU, free, generation 0 (the fencing token counts up from here).
INSERT INTO gpu_lease (lease_name, holder_kind, holder_id, purpose, generation, acquired_at, heartbeat_at, expires_at)
VALUES ('gpu0', NULL, NULL, NULL, 0, NULL, NULL, NULL);

-- One row per registry entry. The revision stays 'unresolved' until the model is first loaded
-- (or `wele setup models` resolves it). wele.registry keeps this list and the WELE_MODEL_* keys in step.
INSERT INTO models (model_key, role, provider, model_id, revision, precision, params, active) VALUES
    ('vad.silero', 'vad', 'onnx', 'Silero VAD', 'unresolved', NULL, '{}', 1),
    ('lid.whisper-large-v3', 'lid', 'ctranslate2', 'Systran/faster-whisper-large-v3', 'unresolved', 'float16', '{}', 1),
    ('asr.whisper-large-v3', 'asr', 'ctranslate2', 'Systran/faster-whisper-large-v3', 'unresolved', 'float16', '{}', 1),
    ('asr.indicconformer-600m', 'asr', 'transformers', 'ai4bharat/indic-conformer-600m-multilingual', 'unresolved', NULL, '{}', 1),
    ('ocr.surya', 'ocr', 'other', 'Surya', 'unresolved', NULL, '{}', 1),
    ('ocr.tesseract', 'ocr', 'tesseract', 'Tesseract 5 with mal, tam, hin, eng', 'unresolved', NULL, '{}', 1),
    ('vlm.qwen3.5-9b', 'vlm', 'ollama', 'qwen3.5:9b', 'unresolved', NULL, '{}', 1),
    ('vlm.qwen3.6-35b-a3b', 'vlm', 'ollama', 'qwen3.6:35b-a3b-coding', 'unresolved', NULL, '{}', 1),
    ('mt.indictrans2-indic-en', 'mt', 'transformers', 'ai4bharat/indictrans2-indic-en-1B', 'unresolved', 'float16', '{}', 1),
    ('mt.indictrans2-en-indic', 'mt', 'transformers', 'ai4bharat/indictrans2-en-indic-1B', 'unresolved', 'float16', '{}', 1),
    ('mt.indictrans2-indic-indic', 'mt', 'transformers', 'ai4bharat/indictrans2-indic-indic-1B', 'unresolved', 'float16', '{}', 1),
    ('embed.bge-m3', 'embed', 'transformers', 'BAAI/bge-m3', 'unresolved', 'float16', '{}', 1),
    ('query_lid.indiclid', 'query_lid', 'other', 'AI4Bharat IndicLID', 'unresolved', NULL, '{}', 1),
    ('rerank.bge-reranker-v2-m3', 'rerank', 'transformers', 'BAAI/bge-reranker-v2-m3', 'unresolved', NULL, '{}', 1);
