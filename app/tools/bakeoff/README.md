# Bake-off and acceptance tooling (I4)

Scores every open model choice against **your own** gold set (WF-07) and checks AC-1 … AC-12. It runs against whatever
exists and says what is missing: a missing clip, model or service is a *skipped* or *pending* row with the fix, never a
made-up number.

## Commands

```bash
wele bakeoff import [--source <folder>]   # check the gold set's layout, hash its files, freeze the hashes
wele bakeoff export-reference <video_id> --language ta   # corrected transcript (I10) -> gold/ta/<id>.txt (+ audio)
wele bakeoff run [--kind asr|ocr|embed|rerank|qa|lid] [--candidate <id>] [--live-qa]
wele bakeoff scorecard [--run <run_id>]  
wele acceptance run [--test-dir <dir>] [--only AC-4] [--upload] [--e2e]  
```

## Gold set layout (`local-storage/bakeoff/`)

| Path | Holds |
|---|---|
| `gold/<en\|hi\|ta\|ml\|mixed>/<clip>.<wav\|flac\|mp3\|m4a\|mp4\|mkv\|webm…>` + `<clip>.txt` | A speech clip and its reference transcript. At least 10 min per language, plus one code-mixed clip of about 5 min (`mixed/`) |
| `frames/<latin\|devanagari\|tamil\|malayalam>/<frame>.png` + `<frame>.txt` | A slide frame and its reference OCR text. About 30 per script |
| `queries/*.json` | `[{"id", "question", "question_language", "video", "video_language", "expected": [{"start","end"} or seconds]}]`. About 40 cross-language pairs. `video` is a clip name (its file name or title in the library) or a video id |

`wele bakeoff import` writes `gold_manifest.json` with the SHA-256 of every file. Every run record repeats those hashes. A frozen
set is never overwritten: importing a changed file is refused.

## What each part measures

| Part | Metric | Notes |
|---|---|---|
| ASR (`asr:en/hi/ta/ml/mixed`) | WER and CER per clip, pooled over a language | Pooled = total errors / total reference length. CER ignores spaces. Mixed clips also get the script-insensitive WER (`normalize.py`) |
| Language ID | Accuracy per chunk, by clip language | The `vad_lid` rule: Whisper probabilities, smoothing, short-chunk repair |
| OCR (`ocr:<script>`) | CER per script; Surya vs Tesseract `mal` for Malayalam | |
| Embeddings, reranking | Recall@5 and MRR overall and per language pair | A hit is a retrieved record overlapping the expected time ± 15 s. The library's `records` artifacts are re-embedded into a scratch Qdrant collection per candidate and deleted; the real index is untouched |
| Answers (`--live-qa`) | Citation accuracy, answer-language correctness | Needs the running API, worker and Ollama, and the model the API uses must be the candidate. Groundedness stays a by-hand check on 20 answers |
| Cost | Seconds per video-hour, peak VRAM | Sampled with the I8 telemetry while the GPU lease is held |

Every GPU section holds the GPU lease. Models load from the local cache only. The e5 and Qwen3-Embedding candidates are not part
of the product stack: if they are not cached, they are skipped (ask before downloading them). `gemma4:12b` likewise needs a pull.

## Judging

`scorecard.py` applies the thresholds: AC-4 targets, AC-5 Recall@5 ≥ 0.80, the swap rules (error rate ≥ 10% better; embeddings
Recall@5 +0.05 with no pair down more than 0.03) and the I16 reranking rule (MRR +0.03, no pair down more than 0.03). A result on
less data than the criterion asks for (under 10 min of audio, under 40 cross-language questions) is **not conclusive**, not a pass.
