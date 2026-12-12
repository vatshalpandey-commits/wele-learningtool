# WeLe backend

One Python 3.12 project (uv) shared by the API, the worker and the `wele` command line.
Run everything from this folder:

```bash
uv sync                    # install the locked dependencies
uv run pytest              # run the tests
uv run wele doctor         # check the toolchain, the services and the models
uv run wele migrate        # create the data folders and apply the SQLite migrations
uv run wele contracts check   # the generated contract types match the JSON Schemas
uv run wele setup models   # one-time model download (needs the internet, see below)
uv run wele-api            # API on http://127.0.0.1:8000
uv run wele-worker         # ingestion worker
```

From the repo root, add `--project app/backend` after `uv run`.

Configuration comes from the `.env` file at the repo root (copy `.env.example`).

## Model setup

`wele setup models` is the one command that goes online. Run `wele setup models --dry-run` first to see
what would be downloaded and how big it is. For the gated IndicConformer model, accept its terms on
Hugging Face and set `HF_TOKEN` to a read token in the terminal for that run only (WeLe never stores or
logs it). It is safe to run again: models that are complete are not touched, and a re-run works offline.
On Windows without Developer Mode the Hugging Face cache copies files instead of linking them; that
works, but a model then takes its full size once per revision.

## Tests never use the internet

`tests/conftest.py` makes any connection to an address other than this PC fail at once. The model
downloader is tested with fake adapters and with the real `huggingface_hub` library against a fake Hub
on localhost.

## Ingestion

Videos arrive by chunked upload (`/api/v1/intakes`), a YouTube link, or the watch folder. Every route ends in
`register_staged_file`: duplicate check by SHA-256 (or YouTube ID), an atomic move to
`videos/<id>/source.<ext>`, the `videos` row, an `ingest` job and the artifact manifest.

* **Worker** (`wele-worker`): takes the oldest highest-priority job, runs its stages in order, reuses stages whose output
  already exists, retries retryable errors after 30 s, 2 min and 10 min, halves the batch size after an out-of-memory
  error, stops at the next batch boundary on cancel or shutdown, and resumes where it stopped after a crash.
  Stages built so far: `probe`, `playback_proxy`, `audio_extract`, `download`. Set `WELE_DEV_ALLOW_MISSING_STAGES=1` to
  let a video pass through the stages that are not built yet (they show as skipped; the video is not marked Ready).
* **FFmpeg and FFprobe** make the playback copy (`remux` or NVENC `transcode`), `poster.webp` and the 16 kHz mono WAV.
  Point `WELE_FFMPEG_PATH` / `WELE_FFPROBE_PATH` at them if they are not on `PATH`. Tests that need FFmpeg skip when it
  is missing.
* **YouTube** downloads run `yt-dlp` as a subprocess. The offline guard opens the YouTube hosts for that one job only.
* **Events**: every state change is a `job_events` row; `GET /api/v1/events` streams them (filters, `Last-Event-ID` replay,
  15 s heartbeat). Events older than 90 days are swept.
* **Media**: `/media/videos/<id>/play|poster`, `/media/frames/<id>/<frame>[/thumb]` with Range, ETag and immutable cache headers.
* **Watch folder**: set `watch_folder` in Settings (a local folder outside OneDrive). Files that stay unchanged for 10 s are
  copied in and registered, then moved to `added/`, `duplicates/` or `failed/` (with a `.reason.txt`).
* **Deleting a video** runs registered hooks first (`wele.storage.deletion.register_delete_hook`; adds the Qdrant one),
  then removes the folders and the rows.

## Speech recognition

`vad_lid` and `asr` live in `wele/asr/` and are registered by `wele-worker` (`register_speech`).

* **Dependencies.** PyTorch and torchaudio come from the CUDA 12.8 wheel index (`[tool.uv.sources]`; Blackwell needs it).
  `onnxruntime-gpu` replaces the CPU-only `onnxruntime` that faster-whisper asks for (`override-dependencies`): both
  install the same module. It's pinned to 1.23.x, a CUDA 12 build that uses PyTorch's CUDA 12.8 libraries: 1.24+ targets
  CUDA 13 and silently falls back to the CPU. `wele doctor` has a row for each piece of the speech stack, and loads ORT's
  CUDA provider for real.
* **IndicConformer** is loaded from its snapshot's own `model_onnx.py` (its `from_pretrained` always goes online). On the
  GPU: about 3.7 GB VRAM, 0.16 s CTC / 0.26 s RNNT per 10 s chunk. On the CPU (voice): about 1 s per 10 s, no VRAM.
* **`vad_lid`.** Silero VAD (bundled with its package, CPU only) finds speech; chunks are at most 15 s. Whisper large-v3
  (`float16`) gives each chunk's language probabilities over en/hi/ta/ml, under one GPU lease per ~5 minutes of audio.
  Writes the `vad_lid` artifact and `videos.primary_language` / `language_shares`.
* **`asr`.** Whisper, still loaded from language ID, transcribes the `en` chunks and is unloaded; IndicConformer then
  transcribes `hi`/`ta`/`ml`/`mixed` chunks, 16 per batch (RNNT, or CTC on a retry after a lease timeout). Repetition,
  no-speech and script guards run before the `asr_segments` artifact is written. A model is unloaded between batches
  whenever another request waits for the GPU.
* **Models load from the local cache only** (`local_files_only`). A missing model fails the stage with `E_MODEL_LOAD`
  and the fix `wele setup models`.
* **Corrections (I10).** `wele.asr.transcript.effective_segments()` is the transcript every later stage reads: the ASR
  segments with `asr_corrections` applied. `PUT /api/v1/videos/{id}/transcript/segments/{segment_id}` appends a
  correction and queues a `rerun_stage` job from `pivot_translation` with `params.scope.segment_ids`; further corrections
  join that job while it is still queued.
* **Voice questions (ADR-0013).** `wele.asr.voice.VoiceTranscriber` transcribes a clip on the CPU with `asr.whisper-voice`
  (faster-whisper small, int8, beam 1; about 1.2 s pinned and 2.3 s in Auto for a warm 10 s clip) or IndicConformer CTC.
  A language pin skips detection; `transcribe_full()` also returns the detection probability (auto-send needs at least 0.6).
  The endpoint arrives with 
* **Refused Host/Origin** answers `E_FORBIDDEN` (403) with `details.header` (ADR-0013).
* **Integration tests** (`tests/test_asr_integration.py`) need the models in the local cache and `WELE_TEST_MEDIA_DIR`
  with one clip per language, named after it: `en.mp4`, `ta_lecture.mkv`, `hi-talk.webm`, `ml.mp4`. They skip otherwise.

## Visual analysis

`frame_candidates`, `frame_gating`, `ocr` and `visual_description` live in `wele/vision/` and are registered by
`wele-worker` (`register_visual`). The frames API is `wele/api/frames_routes.py`.

* **Dependencies.** PySceneDetect, OpenCV (headless only: PySceneDetect's `opencv-python` is excluded in
  `override-dependencies`, both install `cv2`), ImageHash, scikit-image, Pillow, pytesseract, torchvision (CUDA 12.8 index)
  and `surya-ocr` **0.17.1**: the last release with Surya's own torch detection + recognition models. 0.20+ is "Surya 2",
  a VLM that needs a vLLM or llama.cpp server. Surya 0.17 imports `requests` without declaring it, so it is listed.
  It was written for transformers 4; `wele/vision/surya_compat.py` makes it run on transformers 5 (the old config
  token defaults, the `default` RoPE, `post_init` and the tied-weights mapping on `SuryaModel`, rotary frequencies
  built on the CPU, and, after loading, the decoder's `inv_freq` buffer refilled, since transformers 5 leaves it
  uninitialized). Without that last fix Surya loads but writes repeating garbage.
* **`frame_candidates`** (CPU). FFmpeg decodes 2 fps, 640 px wide, grey; PySceneDetect's adaptive detector finds cuts;
  candidates are the cuts plus one frame every `interval_s` (2 s), each with a pHash. The I9 fingerprint (one pHash per
  10 s) goes to `video_fingerprints`. Candidates wait in `tmp/frame_candidates/<video_id>/`; the gate rebuilds them if a
  worker restart emptied `tmp/`.
* **I9.** A strong match (similarity at least `near_duplicate_threshold` over 80 % of the shorter video, offsets up to
  +-60 s) raises `AwaitingInput`: the job goes `awaiting_input` with `params.near_duplicate`, `from_stage = frame_gating`,
  and emits `near_duplicate_detected` and `awaiting_input`. `POST /videos/{id}/near-duplicate`: keep both re-queues it;
  skip deletes the video and links its intake (`state = duplicate`) to the match. Re-runs never ask.
* **`frame_gating`** (CPU, I1). Duplicate / build step / new content, stability, a forced frame every 30 s, the
  240-per-hour budget and the span-end rule (`wele/vision/gating.py`). The build step is "not a duplicate, SSIM >= 0.80,
  < 20 % of blocks changed" (WF-02 section 6), and a duplicate that changes a few blocks becomes the representative, so a
  progressive slide keeps its fullest image. Keyframes are re-extracted at native resolution (PNG) with 320 px WebP
  thumbnails, built in `tmp/` and swapped in; candidates are deleted afterwards.
* **`ocr`** (GPU). Surya in batches of 8 under the GPU lease; lines in reading order; language from the script; the
  Malayalam cross-check with Tesseract `mal+eng` on the CPU after the lease is released; the empty-text rule.
  Surya's files live in its own cache (`%LOCALAPPDATA%\datalab\datalab\Cache\models`); `wele setup models` fetches them
  (hook `wele/vision/setup_hook.py`), and the stage fails with `E_MODEL_LOAD` when they are missing.
* **`visual_description`** (GPU via Ollama). `qwen3.5:9b` must already be in Ollama (never pulled at runtime). One
  request per frame, under one GPU lease per 8 frames: image <= 1,280 px, the OCR text, the WF-02 instructions, the
  output schema as `format`, thinking off, temperature 0.1, `num_ctx` 8192. Invalid output is retried once at 0, then
  replaced by an OCR-based description. The model is unloaded when the stage ends.
* **Frames API.** `GET /videos/{id}/frames` answers `E_NOT_READY` until the video is Ready (like the transcript);
  `GET /videos/{id}/frames/{frame_id}` returns the description and OCR text; `spoken_context_en` stays null until 
* **Tests.** Gating and I9 on synthetic data; OCR on text rendered with Noto fonts (Nirmala UI stands in on Windows)
  with real Tesseract, and with real Surya once it is downloaded; descriptions against a mocked Ollama plus one live call;
  the stages end to end on generated slide videos, including the near-duplicate flow through the API.
