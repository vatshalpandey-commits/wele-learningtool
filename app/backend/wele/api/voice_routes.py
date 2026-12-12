"""``POST /api/v1/voice-questions`` (REST_API "Questions and answers", WF-03 section 7, AC-11).

A multipart upload of one spoken question: ``audio`` (Opus/WebM or WAV, at most 30 s and 5 MB) and an optional
``language_pin`` (``en``, ``hi``, ``ta`` or ``ml``). The clip is transcribed on the CPU and answered with a
``VoiceQuestionResult``; the user confirms the text before it is asked.

**The clip never touches the disk.** Starlette's form parser spools uploads over 1 MB into a temporary file, so the
body is read into memory here (refused above the size limit as it arrives) and split by a small multipart parser.
Errors: 413 ``E_PAYLOAD_TOO_LARGE`` (over 5 MB, or longer than 30 s), 415 ``E_UNSUPPORTED_FILE`` (not Opus/WebM or
WAV, or not decodable), 422 ``E_NO_SPEECH``, 422 ``E_VALIDATION`` (no ``audio`` part, bad pin).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from wele.api.errors import ApiError
from wele.api.state import ApiState, get_state
from wele.asr import voice as voice_module

router = APIRouter(prefix="/api/v1", tags=["qa"])

MAX_CLIP_BYTES = 5 * 1024 * 1024
MAX_BODY_BYTES = MAX_CLIP_BYTES + 64 * 1024  # the clip plus the multipart framing
PINS = ("en", "hi", "ta", "ml")
WEBM_MAGIC = b"\x1a\x45\xdf\xa3"  # the EBML header of WebM / Matroska
# VoiceQuestionResult has no field for the detected language's probability (additionalProperties is false), so it travels in a
# response header, present only when the language was detected and not pinned. The UI skips auto-send below 0.6 (ADR-0013).
LANGUAGE_PROBABILITY_HEADER = "X-WeLe-Language-Probability"


@dataclass
class Part:
    name: str
    filename: str | None
    content_type: str | None
    data: bytes


_DISPOSITION = re.compile(rb';\s*(name|filename)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^;\s]*))', re.I)


def parse_multipart(content_type: str, body: bytes) -> list[Part]:
    """The parts of a ``multipart/form-data`` body. Raises ``ValueError`` when it is malformed."""
    match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.I)
    if not content_type.lower().startswith("multipart/form-data") or not match:
        raise ValueError("The request must be multipart/form-data")
    delimiter = b"--" + (match.group(1) or match.group(2)).encode("latin-1")
    pieces = body.split(delimiter)
    if len(pieces) < 3:
        raise ValueError("The multipart body has no parts")
    parts: list[Part] = []
    for piece in pieces[1:]:
        if piece.startswith(b"--"):  # the closing delimiter
            break
        piece = piece[2:] if piece.startswith(b"\r\n") else piece
        head, sep, data = piece.partition(b"\r\n\r\n")
        if not sep:
            raise ValueError("A multipart part has no headers")
        if data.endswith(b"\r\n"):
            data = data[:-2]
        name = filename = ctype = None
        for line in head.split(b"\r\n"):
            key, _, value = line.partition(b":")
            key = key.strip().lower()
            if key == b"content-disposition":
                for field, quoted, bare in _DISPOSITION.findall(b";" + value):
                    text = (quoted or bare).decode("utf-8", "replace")
                    if field.lower() == b"name":
                        name = text
                    else:
                        filename = text
            elif key == b"content-type":
                ctype = value.strip().decode("latin-1")
        if name is not None:
            parts.append(Part(name, filename, ctype, data))
    return parts


def clip_kind(data: bytes) -> str | None:
    """``webm`` or ``wav`` by the file's own header (the browser's content type is not trusted), else None."""
    if data[:4] == WEBM_MAGIC:
        return "webm"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    return None


async def read_limited(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise ApiError("E_PAYLOAD_TOO_LARGE", f"The clip must be at most {MAX_CLIP_BYTES // (1024 * 1024)} MB")
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise ApiError("E_PAYLOAD_TOO_LARGE", f"The clip must be at most {MAX_CLIP_BYTES // (1024 * 1024)} MB")
        chunks.append(chunk)
    return b"".join(chunks)


def transcribe_clip(state: ApiState, clip: bytes, pin: str | None) -> voice_module.VoiceOutcome:
    transcriber = state.voice_transcriber()
    try:
        return transcriber.transcribe_full(clip, language_pin=pin)  # type: ignore[no-any-return]
    except voice_module.NoSpeech as error:
        raise ApiError("E_NO_SPEECH", str(error)) from None
    except voice_module.ClipTooLong as error:
        raise ApiError("E_PAYLOAD_TOO_LARGE", str(error)) from None
    except voice_module.ClipUnreadable as error:
        raise ApiError("E_UNSUPPORTED_FILE", str(error)) from None


@router.post("/voice-questions")
async def post_voice_question(request: Request) -> JSONResponse:
    state = get_state(request)
    body = await read_limited(request, MAX_BODY_BYTES)
    try:
        parts = parse_multipart(request.headers.get("content-type", ""), body)
    except ValueError as error:
        raise ApiError("E_VALIDATION", str(error)) from None
    del body
    audio = next((p for p in parts if p.name == "audio"), None)
    if audio is None or not audio.data:
        raise ApiError("E_VALIDATION", "audio: the form needs an audio file",
                       details={"errors": [{"loc": ["body", "audio"], "msg": "required"}]})
    if len(audio.data) > MAX_CLIP_BYTES:
        raise ApiError("E_PAYLOAD_TOO_LARGE", f"The clip must be at most {MAX_CLIP_BYTES // (1024 * 1024)} MB")
    if clip_kind(audio.data) is None:
        raise ApiError("E_UNSUPPORTED_FILE", "The clip must be Opus/WebM or WAV")
    pin_part = next((p for p in parts if p.name == "language_pin"), None)
    pin = pin_part.data.decode("utf-8", "replace").strip() if pin_part else ""
    if pin in ("", "auto"):
        pin = ""
    elif pin not in PINS:
        raise ApiError("E_VALIDATION", f"language_pin: must be one of {', '.join(PINS)}",
                       details={"errors": [{"loc": ["body", "language_pin"], "msg": "must be en, hi, ta or ml"}]})
    clip = audio.data
    del parts
    outcome = await run_in_threadpool(transcribe_clip, state, clip, pin or None)
    headers = {}
    if outcome.language_probability is not None:  # a detected language: its probability, so the UI can apply ADR-0013's 0.6 rule
        headers[LANGUAGE_PROBABILITY_HEADER] = f"{outcome.language_probability:.4f}"
    return JSONResponse(outcome.result, headers=headers)
