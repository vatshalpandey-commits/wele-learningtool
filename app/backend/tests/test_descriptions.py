"""Visual descriptions (WF-02 section 5): the request contract against a mocked Ollama, validation, the retry at
temperature 0, the OCR fallback, and one live call to the local Ollama (skipped without it)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from vision_fixtures import slide

from wele.vision import describe as vlm

GOOD = {"visual_kind": "slide", "description_en": 'A slide titled "Lecture topic 1" with three points.',
        "quoted_terms": ["Lecture topic 1"], "code_text": None}


class MockOllama:
    def __init__(self, replies: list[Any], models: list[dict[str, Any]] | None = None) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.models = models if models is not None else [{"name": "qwen3.5:9b", "digest": "56671c2ab9385f9cfcb404638e32cd62d88e3501d"}]

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append((request.url.path, body))
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": self.models})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        reply = self.replies.pop(0)
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": "boom"})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": reply if isinstance(reply, str) else json.dumps(reply)}})

    def client(self) -> vlm.OllamaClient:
        return vlm.OllamaClient(httpx.Client(transport=httpx.MockTransport(self.handler)), "http://127.0.0.1:11434")

    def chats(self) -> list[dict[str, Any]]:
        return [body for path, body in self.requests if path == "/api/chat"]


def big_png(tmp_path: Path) -> Path:
    path = tmp_path / "frame.png"
    slide(1, size=(1920, 1080)).save(path)
    return path


def test_the_request_follows_the_contract(tmp_path: Path) -> None:
    mock = MockOllama([GOOD])
    image = vlm.image_payload(big_png(tmp_path))
    result, outcome = vlm.describe(mock.client(), "qwen3.5:9b", image, "Lecture topic 1\nPoint 1")
    assert (result, outcome) == (GOOD, "ok")
    (body,) = mock.chats()
    assert body["model"] == "qwen3.5:9b" and body["stream"] is False and body["think"] is False
    assert body["options"] == {"temperature": 0.1, "num_ctx": 8192}
    assert body["keep_alive"] == "5m"
    assert body["format"] == vlm.OUTPUT_SCHEMA and "frame_id" not in body["format"]["properties"]
    system, user = body["messages"]
    assert system["role"] == "system" and "120 words" in system["content"] and "unreadable" in system["content"]
    assert "Lecture topic 1\nPoint 1" in user["content"]
    with Image.open(io.BytesIO(base64.b64decode(user["images"][0]))) as sent:
        assert max(sent.size) == 1280 and sent.format == "PNG"


def test_the_output_schema_is_the_artifact_item_without_frame_id() -> None:
    schema = json.loads((Path(__file__).parents[3] / "specs/data-contracts/schemas/stage_artifacts.schema.json").read_text(encoding="utf-8"))
    item = schema["$defs"]["visual_descriptions"]["properties"]["frames"]["items"]
    assert set(item["required"]) - {"frame_id"} == set(vlm.OUTPUT_SCHEMA["required"])
    assert set(vlm.OUTPUT_SCHEMA["properties"]["visual_kind"]["enum"]) == set(vlm.VISUAL_KINDS)


def test_an_invalid_reply_is_retried_once_at_temperature_zero() -> None:
    mock = MockOllama(["not json", {**GOOD, "visual_kind": "code", "code_text": "print(1)"}])
    result, outcome = vlm.describe(mock.client(), "qwen3.5:9b", "aW1n", "print(1)")
    assert outcome == "retried" and result["code_text"] == "print(1)"
    assert [c["options"]["temperature"] for c in mock.chats()] == [0.1, 0.0]


@pytest.mark.parametrize("bad", [
    {"visual_kind": "poster", "description_en": "x", "quoted_terms": [], "code_text": None},
    {"visual_kind": "slide", "description_en": "  ", "quoted_terms": [], "code_text": None},
    {"visual_kind": "slide", "description_en": "x", "quoted_terms": [], "code_text": None, "extra": 1},
    {"visual_kind": "slide", "description_en": "x"},
])
def test_two_failures_fall_back_to_the_ocr_text(bad: dict[str, Any]) -> None:
    mock = MockOllama([bad, 500])
    result, outcome = vlm.describe(mock.client(), "qwen3.5:9b", "aW1n", "Gradient  descent\nstep size")
    assert outcome == "fallback"
    assert result == {"visual_kind": "other", "description_en": 'A frame whose on-screen text reads: "Gradient descent step size"',
                      "quoted_terms": [], "code_text": None}
    assert len(mock.chats()) == 2


def test_an_empty_code_text_becomes_null() -> None:
    assert vlm.parse(json.dumps({**GOOD, "code_text": ""}))["code_text"] is None  # type: ignore[index]


def test_find_matches_the_model_name_and_reads_the_digest() -> None:
    mock = MockOllama([], models=[{"name": "other:latest", "digest": "aa"}, {"name": "qwen3.5:9b", "digest": "sha256:bb12cd34ef56"}])
    found = mock.client().find("qwen3.5:9b")
    assert found == vlm.VlmModel("qwen3.5:9b", "bb12cd34ef56")
    assert MockOllama([], models=[]).client().find("qwen3.5:9b") is None


def test_ollama_down_is_reported_as_unavailable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = vlm.OllamaClient(httpx.Client(transport=httpx.MockTransport(refuse)), "http://127.0.0.1:11434")
    with pytest.raises(vlm.OllamaUnavailable):
        client.find("qwen3.5:9b")
    with pytest.raises(vlm.OllamaUnavailable):
        vlm.describe(client, "qwen3.5:9b", "aW1n", "")


def _live_client() -> vlm.OllamaClient | None:
    client = vlm.OllamaClient(httpx.Client(trust_env=False), "http://127.0.0.1:11434")
    try:
        return client if client.find("qwen3.5:9b") is not None else None
    except vlm.OllamaUnavailable:
        return None


def test_live_description_of_a_slide(tmp_path: Path) -> None:
    client = _live_client()
    if client is None:
        pytest.skip("Ollama with qwen3.5:9b is not running")
    path = big_png(tmp_path)
    try:
        result, outcome = vlm.describe(client, "qwen3.5:9b", vlm.image_payload(path),
                                       "Lecture topic 1: BBB\nPoint 1 of slide 1 explains item A\nPoint 2 of slide 1 explains item B")
    finally:
        client.unload("qwen3.5:9b")
    assert outcome in ("ok", "retried"), result
    assert result["visual_kind"] in vlm.VISUAL_KINDS
    assert "topic" in result["description_en"].lower() or "point" in result["description_en"].lower()
