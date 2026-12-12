"""Answer generation with the local Ollama (M9, WF-04 section 6), streaming included (I19).

* Default: ``qwen3.5:9b``, thinking off, temperature 0.2, ``num_ctx`` 16,384.
* Deep mode: ``qwen3.6:35b-a3b`` with thinking on (slower: the model is split between CPU and GPU).
* The answer JSON Schema goes in ``format``. Evidence is listed as E1, E2, ...; the instructions are the prompt
  contract of WF-04 section 6.

:class:`SentenceStream` reads the streamed JSON as it arrives and hands out each item of ``sentences`` as soon as
its closing brace arrives, so it can be checked and sent as ``qa_partial`` before the answer is complete.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator, Sequence
from typing import Any, Protocol

import httpx

from wele.prompting import fence, with_rule
from wele.qa.evidence import Evidence
from wele.qa.intent import Intent, hms
from wele.vision.describe import OllamaClient, OllamaUnavailable, VlmModel

log = logging.getLogger("wele.qa")

ANSWER_MODEL_KEY = "vlm.qwen3.5-9b"
DEEP_MODEL_KEY = "vlm.qwen3.6-35b-a3b"
KEEP_ALIVE = "5m"
REQUEST_TIMEOUT_S = 300.0  # per read: a streamed answer resets it with every chunk, so it cannot bound a stream alone
# The whole streamed answer must finish within this time, and the model may write at most this many tokens. Without
# both, a model that keeps generating (for example whitespace inside the JSON) streamed forever and the turn never ended.
STREAM_DEADLINE_S = 240.0
DEEP_STREAM_DEADLINE_S = 900.0  # deep mode thinks first, with the model split between CPU and GPU
MAX_ANSWER_TOKENS = 1536
DEEP_MAX_ANSWER_TOKENS = 8192

# The model's structured output (WF-04 "Answer output schema").
ANSWER_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "WeLe answer (model structured output)",
    "type": "object",
    "required": ["sentences", "insufficient_evidence"],
    "additionalProperties": False,
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                # ADR-0020: `form` is required of the model (it left an optional one out every time on real lectures);
                # stored answers and the API keep it optional.
                "required": ["text", "citations", "form"],
                "additionalProperties": False,
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "citations": {"type": "array", "items": {"type": "string", "pattern": "^E[0-9]+$"}, "minItems": 1},
                    # ADR-0020: a bullet or a numbered step; plain text when absent
                    "form": {"type": "string", "enum": ["text", "item", "step"]},
                },
            },
        },
        "insufficient_evidence": {"type": "boolean"},
        "suggested_evidence": {"type": "array", "items": {"type": "string", "pattern": "^E[0-9]+$"}},
    },
}

INSTRUCTIONS = """You are a tutor answering a student's question about a lecture video, using only the numbered evidence you are given. Answer with JSON only, matching the given schema.

Rules:
1. Answer only from the evidence. If it is not enough, set insufficient_evidence to true, write no sentences you cannot support, and list the closest evidence keys in suggested_evidence.
2. Every sentence cites at least one evidence key (E1, E2, ...) in its citations list. Do not write the keys inside the text.
3. Never invent a timestamp. Mention a time only as it appears in the evidence you cite.
4. For a question about one point in time, rely on the evidence marked PRIMARY.
5. Write in English. Keep quoted on-screen text in its original script.

How to answer (ADR-0018):
6. The first sentence answers the question. Do not greet, do not praise the question, and do not repeat the question. Do not start with "This lecture", "The lecture" or "In this lecture": start with the subject itself, unless the student asks who said something.
7. Let the length follow the question: a "what is" question gets two or three sentences; a summary or "key ideas" gets a short list; "step by step" or "how do I" gets numbered steps. Never more than ten sentences.
8. Give every sentence a form: form "text" for a plain sentence, form "item" for each point of a list, form "step" for each numbered step. Summaries and key ideas are lists; "step by step" answers are steps, after at most one plain lead-in sentence. Do not number the steps yourself.
9. Use plain, short sentences a first-year student understands."""

MAP_INSTRUCTIONS = """You summarize one time window of a lecture video for a later answer, using only the numbered evidence. Answer with JSON only, matching the given schema.
Write up to four English sentences about what in this window helps answer the question. Every sentence cites the evidence keys it uses. Never invent timestamps. If nothing in the window is relevant, return no sentences and set insufficient_evidence to true."""

REMINDERS = {
    "point": "Reminder: the question is about the moment {t}. Cite at least one evidence item whose time span is within 15 seconds of {t}, preferably the PRIMARY evidence.",
    "visual": "Reminder: the question is about what is on screen at {t}. Cite at least one slide description or on-screen text (OCR) evidence item.",
    "general": "Reminder: every sentence must cite evidence keys that exist in the list, and times must come from the cited evidence.",
}


class LlmClient(Protocol):
    def find(self, name: str) -> VlmModel | None: ...
    def chat(self, body: dict[str, Any]) -> str: ...
    def stream(self, body: dict[str, Any]) -> Iterator[str]: ...


class OllamaChat(OllamaClient):
    """:class:`wele.vision.describe.OllamaClient` plus streamed chat."""

    def chat(self, body: dict[str, Any]) -> str:
        response = self._post("/api/chat", {**body, "stream": False}, timeout=REQUEST_TIMEOUT_S)
        response.raise_for_status()
        return str(response.json().get("message", {}).get("content", ""))

    def stream(self, body: dict[str, Any]) -> Iterator[str]:
        """Yields the answer's text as it arrives. Raises ``httpx.ReadTimeout`` once the whole answer has taken longer than
        its deadline (the caller then falls back, as for any other failed request)."""
        deadline_s = DEEP_STREAM_DEADLINE_S if body.get("think") else STREAM_DEADLINE_S
        started = time.monotonic()
        try:
            with self.http.stream("POST", f"{self.base}/api/chat", json={**body, "stream": True}, timeout=REQUEST_TIMEOUT_S) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if time.monotonic() - started > deadline_s:
                        raise httpx.ReadTimeout(f"The answer took longer than {deadline_s:.0f} s; stopped waiting for it")
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise httpx.HTTPError(str(data["error"]))
                    content = data.get("message", {}).get("content", "")
                    if content:
                        yield str(content)
                    if data.get("done"):
                        return
        except httpx.ConnectError as error:
            raise OllamaUnavailable(f"Ollama is not reachable at {self.base}: {error}") from None


def describe_intent(intent: Intent) -> str:
    if intent.kind == "point" and intent.t is not None:
        return f"The question is about the moment {hms(intent.t)} of the video."
    if intent.kind == "visual" and intent.t is not None:
        return f"The question is about what is on screen at {hms(intent.t)}."
    if intent.kind == "range" and intent.t1 is not None and intent.t2 is not None:
        return f"The question is about the part of the video from {hms(intent.t1)} to {hms(intent.t2)}."
    if intent.kind == "summary":
        return "The question asks for a summary of the video."
    if intent.kind == "library":
        return "The question is about the whole library; the evidence comes from several videos, labelled with their titles."
    return ""


def answer_body(model: str, question: str, question_en: str | None, intent: Intent, evidence: Sequence[Evidence], *,
                deep: bool, temperature: float, num_ctx: int, images: Sequence[str] = (), reminder: str | None = None,
                instructions: str = INSTRUCTIONS, listing: str | None = None) -> dict[str, Any]:
    """The /api/chat body. ``listing`` replaces the evidence list (the reduce step of map-reduce)."""
    with_title = intent.kind == "library"
    if listing is None:
        listing ="\n\n".join(e.render(with_title=with_title) for e in evidence) or "(no evidence was found)"
    parts = [f"Question: {question}"]
    if question_en and question_en != question:
        parts.append(f"Question in English: {question_en}")
    hint = describe_intent(intent)
    if hint:
        parts.append(hint)
    parts.append(f"Evidence:\n{fence(listing)}")
    if images:
        parts.append("The attached image(s) are the keyframes of the frame evidence.")
    if reminder:
        parts.append(reminder)
    user: dict[str, Any] = {"role": "user", "content": "\n\n".join(parts)}
    if images:
        user["images"] = list(images)
    return {"model": model, "think": deep, "keep_alive": KEEP_ALIVE, "format": ANSWER_SCHEMA,
            "options": {"temperature": temperature, "num_ctx": num_ctx,
                        "num_predict": DEEP_MAX_ANSWER_TOKENS if deep else MAX_ANSWER_TOKENS},
            "messages": [{"role": "system", "content": with_rule(instructions)}, user]}


def parse_answer(content: str) -> dict[str, Any] | None:
    """The model's answer if it matches the schema (sentences with an empty text or no citation are dropped later)."""
    import jsonschema

    try:
        value = json.loads(content)
        if isinstance(value, dict) and isinstance(value.get("sentences"), list):
            value["sentences"] = [s for s in value["sentences"] if isinstance(s, dict) and str(s.get("text", "")).strip()]
        jsonschema.validate(value, {**ANSWER_SCHEMA, "properties": {**ANSWER_SCHEMA["properties"], "sentences": {
            "type": "array", "items": {"type": "object", "required": ["text", "citations"]}}}})
    except (ValueError, TypeError, jsonschema.ValidationError):
        return None
    return value  # type: ignore[no-any-return]


class SentenceStream:
    """Finds each complete object of the top-level ``sentences`` array in streamed JSON text."""

    def __init__(self) -> None:
        self.buffer = ""
        self._pos = 0
        self._depth = 0
        self._in_string = False
        self._escape = False
        self._string_start = -1
        self._last_key: str | None = None
        self._array_depth: int | None = None  # depth inside the sentences array
        self._item_start = -1

    def feed(self, chunk: str) -> list[dict[str, Any]]:
        self.buffer += chunk
        found: list[dict[str, Any]] = []
        text = self.buffer
        while self._pos < len(text):
            ch = text[self._pos]
            if self._in_string:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_string = False
                    if self._depth == 1:
                        try:
                            self._last_key = json.loads(text[self._string_start:self._pos + 1])
                        except ValueError:
                            self._last_key = None
            elif ch == '"':
                self._in_string, self._string_start = True, self._pos
            elif ch in "{[":
                self._depth += 1
                if ch == "[" and self._depth == 2 and self._last_key == "sentences":
                    self._array_depth = 2
                elif ch == "{" and self._array_depth is not None and self._depth == self._array_depth + 1:
                    self._item_start = self._pos
            elif ch in "}]":
                if ch == "}" and self._array_depth is not None and self._depth == self._array_depth + 1 and self._item_start >= 0:
                    try:
                        item = json.loads(text[self._item_start:self._pos + 1])
                        if isinstance(item, dict):
                            found.append(item)
                    except ValueError:
                        pass
                    self._item_start = -1
                if ch == "]" and self._array_depth is not None and self._depth == self._array_depth:
                    self._array_depth = None
                self._depth -= 1
            self._pos += 1
        return found
