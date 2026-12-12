# Third-party models, tools and libraries

ADR-0027. Every licence below was read on 2026-11-13 from the files on this PC: the model cards in the Hugging Face
cache, the installed packages' metadata, the tools' own licence files, and `ollama show`. Where no local file states it,
the row says so instead of guessing. **This is an inventory, not legal advice.**

## Flags: read these before giving WeLe to anyone else

| Item | Why it matters |
|---|---|
| **Surya OCR** (code, `surya-ocr` 0.17.1) | **GPL-3.0-or-later.** Distributing WeLe together with Surya means the combined program's source must be offered under the GPL |
| **Surya OCR model weights** (`text_detection/2025_05_07`, `text_recognition/2025_09_23`) | Their model cards say *"License: More Information Needed"*. Upstream has published other terms for these weights (including limits on commercial use); confirm with Datalab before any redistribution or commercial use |
| **FFmpeg** (the winget "full_build", 9.0.2) | Built with `--enable-gpl --enable-version3`: **GPL-3.0**. Fine to use on this PC; shipping that build obliges you to offer its source |
| **IndicConformer** (`ai4bharat/indic-conformer-600m-multilingual`) | The card says MIT, but the download is **gated**: each user must accept AI4Bharat's terms on Hugging Face |
| **IndicLID** (AI4Bharat GitHub release v1.0) | No licence file arrives with the zip files; the upstream repository states MIT. Not verified from a local file |
| **IndicBERTv2 tokenizer** (`ai4bharat/IndicBERTv2-MLM-only`) | Only the tokenizer files are cached, without a model card. Licence not verified from a local file |
| **Qdrant** (`C:\dev\tools\qdrant\qdrant.exe`) | No licence file next to the binary. Upstream states Apache-2.0. Not verified from a local file |
| **pystray** (the tray icon) | LGPL-3.0: fine as a separately installed library; keep it replaceable if WeLe is ever bundled |

## Models

| Model key | Model | Licence (source) |
|---|---|---|
| `asr.whisper-large-v3`, `lid.whisper-large-v3` | Systran/faster-whisper-large-v3 | MIT (model card) |
| `asr.whisper-voice` | Systran/faster-whisper-small | MIT (model card) |
| `asr.indicconformer-600m` | ai4bharat/indic-conformer-600m-multilingual | MIT (model card); gated download |
| `mt.indictrans2-*` (3) | ai4bharat/indictrans2-{indic-en,en-indic,indic-indic}-1B | MIT (model cards) |
| `embed.bge-m3` | BAAI/bge-m3 | MIT (model card) |
| `rerank.bge-reranker-v2-m3` | BAAI/bge-reranker-v2-m3 | Apache-2.0 (model card) |
| `vlm.qwen3.5-9b` | qwen3.5:9b (Ollama) | Apache-2.0 (`ollama show`) |
| `vlm.qwen3.6-35b-a3b` | qwen3.6:35b-a3b-coding (Ollama) | Apache-2.0 (`ollama show`) |
| `vad.silero` | Silero VAD (bundled in `silero-vad` 6.2.3) | MIT (package metadata) |
| `ocr.surya` | Surya detection and recognition | See the flags |
| `query_lid.indiclid` | IndicLID-FTR and IndicLID-BERT | See the flags |
| `ocr.tesseract` | Tesseract 5 with eng, hin, tam, mal | Apache-2.0 (`C:\Program Files\Tesseract-OCR\doc\LICENSE`) |
| (tests only) | facebook/mms-tts-hin, for the spoken test question | Not shipped; used only by `tests/test_multilingual_live.py` |

## Tools

| Tool | Licence (source) |
|---|---|
| FFmpeg 9.0.2 full build | GPL-3.0 (`ffmpeg -version`: `--enable-gpl --enable-version3`) |
| Tesseract 5 | Apache-2.0 (its `doc\LICENSE`) |
| Qdrant | See the flags |
| Ollama | MIT upstream; not verified from a local file |
| yt-dlp and Deno | Installed with winget, outside WeLe's environment; not inventoried here |

## Python libraries (main ones, from package metadata)

| Package | Licence |
|---|---|
| torch 2.11.0, uvicorn, httpx, psutil, soundfile, nvidia-ml-py | BSD-3-Clause / BSD |
| transformers, huggingface-hub, safetensors, opencv-python-headless, pytesseract, regex | Apache-2.0 |
| faster-whisper, ctranslate2, onnxruntime-gpu, fastapi, pydantic, typer, jsonschema, fasttext-predict, silero-vad | MIT |
| numpy | BSD-3-Clause and others (0BSD, MIT, Zlib, CC0-1.0) |
| pillow 13.0.0 | MIT-CMU (ADR-0032; 10.4 said HPND) |
| sentencepiece 0.2.1 | No licence field in its metadata (upstream: Apache-2.0) |
| surya-ocr 0.17.1 | GPL-3.0-or-later (see the flags) |
| pystray 0.19.5 | LGPL-3.0 (see the flags) |

## Frontend runtime dependencies (from each package's `package.json`)

| Packages | Licence |
|---|---|
| react, react-dom, react-router-dom, @tanstack/react-query, @tanstack/react-virtual, @radix-ui/* (7), sonner, clsx, tailwind-merge | MIT |
| lucide-react | ISC |
| @fontsource/inter, @fontsource/noto-sans-{devanagari,malayalam,tamil,mono} | OFL-1.1 (fonts) |
