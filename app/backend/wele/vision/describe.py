"""Visual descriptions with ``qwen3.5:9b`` through the local Ollama (WF-02 section 5).

One request per kept frame: the PNG (longest side <= 1,280 px), the frame's OCR text, the description
instructions and the output JSON Schema as ``format``. Thinking off, temperature 0.1, ``num_ctx`` 8192,
``keep_alive`` 5 min. A response that fails validation is retried once at temperature 0; if that fails too, a
description is built from the OCR text (``visual_kind = other``). Frames go only to the local Ollama, and the
model is never pulled at runtime.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from wele.prompting import fence, with_rule

log = logging.getLogger("wele.vision")

VLM_KEY = "vlm.qwen3.5-9b"
MAX_IMAGE_SIDE = 1280
NUM_CTX = 8192
TEMPERATURE = 0.1
RETRY_TEMPERATURE = 0.0
KEEP_ALIVE = "5m"
REQUEST_TIMEOUT_S = 180.0
FALLBACK_MAX_CHARS = 600
VISUAL_KINDS = ("slide", "diagram", "chart", "code", "photo", "other")

# One frame item of the visual_descriptions artifact, without frame_id (stage_artifacts.schema.json).
OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["visual_kind", "description_en", "quoted_terms", "code_text"],
    "additionalProperties": False,
    "properties": {
        "visual_kind": {"enum": list(VISUAL_KINDS)},
        "description_en": {"type": "string", "minLength": 1},
        "quoted_terms": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "code_text": {"type": ["string", "null"]},
    },
}

INSTRUCTIONS = """You describe one frame of a lecture video for a search index. Answer with JSON only, matching the given schema.

Rules:
- visual_kind: classify the frame as slide, diagram, chart, code, photo or other.
- Write description_en in English. Quote on-screen terms exactly, in their original script, inside quotation marks, and list them in quoted_terms.
- Slides: the title, then the key points, in 120 words or fewer.
- Diagrams: the entities, how they connect, which way the flow goes, and what the diagram shows.
- Charts: the chart type, axes and units, the trend, and notable values.
- Code: the language and what the code does. Copy the code verbatim into code_text. For any other frame, code_text is null.
- Grounding: use the OCR text for exact wording. Never invent text that is not visible. Write "unreadable" where text cannot be read."""

PROMPT_VERSION = hashlib.sha256((INSTRUCTIONS + json.dumps(OUTPUT_SCHEMA, sort_keys=True)).encode()).hexdigest()[:12]


class OllamaUnavailable(Exception):
    pass


class ModelNotPulled(Exception):
    pass


@dataclass(frozen=True)
class VlmModel:
    name: str
    digest: str


class VlmClient(Protocol):
    def find(self, name: str) -> VlmModel | None: ...
    def load(self, name: str) -> None: ...
    def unload(self, name: str) -> None: ...
    def chat(self, body: dict[str, Any]) -> str: ...


def _same_model(a: str, b: str) -> bool:
    def norm(name: str) -> str:
        return name if ":" in name else f"{name}:latest"
    return norm(a) == norm(b)


class OllamaClient:
    """The few Ollama calls the stage needs, over a client from the offline guard (loopback only)."""

    def __init__(self, http: httpx.Client, base_url: str) -> None:
        self.http, self.base = http, base_url.rstrip("/")

    def _post(self, path: str, body: dict[str, Any], timeout: float) -> httpx.Response:
        try:
            return self.http.post(f"{self.base}{path}", json=body, timeout=timeout)
        except httpx.ConnectError as error:
            raise OllamaUnavailable(f"Ollama is not reachable at {self.base}: {error}") from None

    def find(self, name: str) -> VlmModel | None:
        try:
            response = self.http.get(f"{self.base}/api/tags", timeout=10.0)
        except httpx.HTTPError as error:
            raise OllamaUnavailable(f"Ollama is not reachable at {self.base}: {error}") from None
        response.raise_for_status()
        for model in response.json().get("models", []):
            if _same_model(model.get("name", ""), name):
                return VlmModel(model["name"], str(model.get("digest", "")).removeprefix("sha256:"))
        return None

    def load(self, name: str) -> None:
        response = self._post("/api/generate", {"model": name, "keep_alive": KEEP_ALIVE}, timeout=REQUEST_TIMEOUT_S)
        response.raise_for_status()

    def unload(self, name: str) -> None:
        try:
            self._post("/api/generate", {"model": name, "keep_alive": 0}, timeout=30.0)
        except (OllamaUnavailable, httpx.HTTPError):
            log.warning("Could not ask Ollama to unload %s", name)

    def chat(self, body: dict[str, Any]) -> str:
        response = self._post("/api/chat", body, timeout=REQUEST_TIMEOUT_S)
        response.raise_for_status()
        return str(response.json().get("message", {}).get("content", ""))


def image_payload(path: Any) -> str:
    """The PNG, scaled so its longest side is at most 1,280 px, as base64."""
    from PIL import Image

    with Image.open(path) as opened:
        image = opened.convert("RGB")
        if max(image.size) > MAX_IMAGE_SIDE:
            image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def request_body(model: str, image_b64: str, ocr_text: str, temperature: float) -> dict[str, Any]:
    ocr = ocr_text.strip() or "(no text was recognized)"
    return {
        "model": model, "stream": False, "think": False, "keep_alive": KEEP_ALIVE, "format": OUTPUT_SCHEMA,
        "options": {"temperature": temperature, "num_ctx": NUM_CTX},
        "messages": [
            {"role": "system", "content": with_rule(INSTRUCTIONS, "ocr")},
            {"role": "user", "content": f"OCR text of this frame:\n{fence(ocr, 'ocr')}\n\nDescribe the frame.", "images": [image_b64]},
        ],
    }


def parse(content: str) -> dict[str, Any] | None:
    """The validated description, or None when the reply does not match the schema."""
    import jsonschema

    try:
        value = json.loads(content)
    except (ValueError, TypeError):
        return None
    if isinstance(value, dict) and value.get("code_text") == "":
        value["code_text"] = None
    try:
        jsonschema.validate(value, OUTPUT_SCHEMA)
    except jsonschema.ValidationError:
        return None
    if not value["description_en"].strip():
        return None
    value["description_en"] = value["description_en"].strip()
    value["quoted_terms"] = [t for t in (s.strip() for s in value["quoted_terms"]) if t]
    if value["code_text"] is not None and not value["code_text"].strip():
        value["code_text"] = None
    return value  # type: ignore[no-any-return]


def fallback(ocr_text: str) -> dict[str, Any]:
    text = " ".join(ocr_text.split())
    if text:
        if len(text) > FALLBACK_MAX_CHARS:
            text = text[:FALLBACK_MAX_CHARS].rstrip() + "…"
        description = f'A frame whose on-screen text reads: "{text}"'
    else:
        description = "A frame with no readable text; it could not be described."
    return {"visual_kind": "other", "description_en": description, "quoted_terms": [], "code_text": None}


def describe(client: VlmClient, model: str, image_b64: str, ocr_text: str) -> tuple[dict[str, Any], str]:
    """One frame: (description, outcome) where outcome is ``ok``, ``retried`` or ``fallback``."""
    for attempt, temperature in enumerate((TEMPERATURE, RETRY_TEMPERATURE)):
        try:
            content = client.chat(request_body(model, image_b64, ocr_text, temperature))
        except OllamaUnavailable:
            raise
        except (httpx.HTTPError, ValueError) as error:
            log.warning("Ollama request failed (attempt %d): %s", attempt + 1, error)
            continue
        parsed = parse(content)
        if parsed is not None:
            return parsed, "ok" if attempt == 0 else "retried"
        log.warning("The description did not match the schema (attempt %d)", attempt + 1)
    return fallback(ocr_text), "fallback"
