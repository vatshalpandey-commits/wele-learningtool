# WeLe: Multilingual Video Understanding & QA

WeLe turns a lecture video in English (`en`), Hindi (`hi`), Tamil (`ta`) or Malayalam (`ml`) into something you can search and question. It runs entirely on your own computer, with no cloud.

- **Transcribes** speech in all four languages, in their own scripts.
- **Reads** slides, diagrams and code shown on screen.
- **Indexes** everything in a local vector database.
- **Answers** typed or spoken questions in any of the four languages. Every answer sentence cites the exact second or slide it came from, and clicking a citation jumps the video there.

Also included: synced transcript, chapter outline, translated captions (VTT/SRT), notes, resume, quiz cards, a job tracker and an interface in all four languages.

## How it works

Four local processes: a React web app served by a FastAPI server, a background worker for the GPU jobs, Qdrant (vector search) and Ollama (vision and answer model). Data lives in SQLite and a local folder. Nothing leaves the machine except a YouTube link you submit.

## What you need

Built and tested on Windows 11 with an NVIDIA RTX GPU (12 GB VRAM) and 32 GB RAM. Allow roughly 25–35 GB of disk for the AI models.

| Tool | Notes |
|---|---|
| NVIDIA driver | Must support CUDA 12.8 or newer |
| Python 3.12 and [uv](https://docs.astral.sh/uv/) | Backend |
| Node.js 26 | Frontend |
| FFmpeg (full build with NVENC) | `ffmpeg` and `ffprobe` on PATH |
| [Qdrant](https://github.com/qdrant/qdrant/releases) 1.19+ | Windows build; bind it to `127.0.0.1` |
| [Ollama](https://ollama.com) 0.40+ | Runs the Qwen models |
| Tesseract OCR 5 | With the Hindi, Tamil and Malayalam language packs |
| yt-dlp and Deno | Only for YouTube links |
| Hugging Face account | Accept the terms of `ai4bharat/indic-conformer-600m-multilingual` and create a read token |

## Download

```powershell
git clone https://github.com/vatshalpandey-commits/WeLe-LearningTool.git
cd WeLe-LearningTool
Copy-Item .env.example .env
```

Edit `.env` if your tools are not on PATH or you want the data folder somewhere else. Keep the data folder outside OneDrive.

## Install

```powershell
cd app\backend
uv sync
cd ..\frontend
npm ci
npm run build
```

Start Qdrant and Ollama, then check the machine:

```powershell
cd ..\backend
uv run wele doctor
```

## Download the AI models (one time, needs internet)

```powershell
$env:HF_TOKEN = "<your Hugging Face read token>"
uv run wele setup models --dry-run   # shows what will be downloaded and how big
uv run wele setup models
uv run wele doctor                   # every model row should now be OK
```

The token is used for that terminal session only and is never stored.

## Run

Open two terminals in `app\backend`:

```powershell
uv run wele-api      # the web app and API on http://127.0.0.1:8000
```

```powershell
uv run wele-worker   # processes videos, one job at a time
```

Open http://localhost:8000. The first visit shows a setup wizard that checks the same things as `wele doctor`.

## Use

1. **Add a video.** Drag a file (MP4, MKV, MOV, WEBM, AVI) onto the Library page, paste a YouTube link, or set a watch folder in Settings. Progress appears under Activity. Long lectures take a while; each stage shows an estimate.
2. **Watch.** Open the lecture. The transcript scrolls with the video, and the Slides and Outline tabs show what was on screen.
3. **Ask.** Type a question in English, Hindi, Tamil or Malayalam (romanized Hindi works too), or press the microphone. Scope it to this video or the whole library. Questions like "what is explained at 15:00?" are understood.
4. **Check the answer.** Click a citation to jump the video to that second. "Look closer" sends the actual frame to the vision model.
5. **Study.** Take notes, translate the transcript, download captions, or use the quiz cards and chapter checkpoints.

Backups, storage clean-up and sharing a lecture as a bundle are under Settings.

## Development

```powershell
cd app\backend
uv run pytest -m "not live"              # backend tests (no GPU or models needed)
uv run ruff check wele tests
uv run mypy
uv run wele contracts check              # generated types match specs/*/schemas
cd ..\frontend
npm test                                  # unit tests
npx playwright test                       # browser end-to-end tests
```

## Repository layout

| Folder | Contents |
|---|---|
| `app/backend` | FastAPI API, worker, `wele` command line, tests |
| `app/frontend` | React 19 + TypeScript web app |
| `app/tools` | Language bake-off and acceptance tooling |
| `app/scripts` | `ci.ps1`, the one-command quality gate |
| `specs` | JSON Schemas that the backend and frontend types are generated from |
| `local-storage` | Runtime data (videos, audio, frames, databases). Never committed |

## Licence

See [LICENSE](LICENSE). Third-party model and library licences are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
