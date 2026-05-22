"""OpenAI-compatible client unit tests — network-free via httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from cv_pseudonymiser.services.llm_client import (
    LLMConnectionError,
    LLMResponseError,
    OpenAICompatibleClient,
)


def _chat_completion(content: str) -> dict:
    """Wrap a content string in an OpenAI-compatible chat-completion envelope."""

    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _client(handler) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        base_url="http://test.local/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )


# -- list_models -----------------------------------------------------------


def test_list_models_returns_ids_for_openai_shape() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models")
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "gemma2:9b", "object": "model"},
                    {"id": "qwen2.5:7b", "object": "model"},
                ],
            },
        )

    assert _client(handler).list_models() == ["gemma2:9b", "qwen2.5:7b"]


def test_list_models_tolerates_bare_list_shape() -> None:
    """Some servers return ``[{id: ...}, ...]`` directly without the wrapper."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"id": "m1"}, {"id": "m2"}])

    assert _client(handler).list_models() == ["m1", "m2"]


def test_list_models_raises_connection_error_on_5xx() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream is down")

    with pytest.raises(LLMConnectionError):
        _client(handler).list_models()


def test_bearer_token_is_sent() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("Authorization", "")
        return httpx.Response(200, json={"data": []})

    client = OpenAICompatibleClient(
        base_url="http://test.local/v1",
        model="x",
        api_key="secret-token",
        transport=httpx.MockTransport(handler),
    )
    client.list_models()
    assert captured["auth"] == "Bearer secret-token"


# -- detect_identifiers ----------------------------------------------------


def test_detect_identifiers_parses_valid_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        # The system prompt should be in messages[0]; user text in messages[1].
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["role"] == "user"
        assert body["temperature"] == 0.0
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json=_chat_completion(
                '{"entities":[{"type":"NAME","text":"Anna Schmidt"},'
                '{"type":"EMAIL","text":"anna@example.at"}]}'
            ),
        )

    entities = _client(handler).detect_identifiers(
        "Lebenslauf...", system_prompt="Extract identifiers."
    )
    assert [(e.type.value, e.text) for e in entities] == [
        ("NAME", "Anna Schmidt"),
        ("EMAIL", "anna@example.at"),
    ]


def test_detect_strips_markdown_fences_around_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_completion(
                '```json\n{"entities":[{"type":"NAME","text":"Anna"}]}\n```'
            ),
        )

    entities = _client(handler).detect_identifiers("x", system_prompt="x")
    assert entities[0].text == "Anna"


def test_detect_raises_response_error_on_invalid_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion("not actually json {"))

    with pytest.raises(LLMResponseError, match="valid JSON"):
        _client(handler).detect_identifiers("x", system_prompt="x")


def test_detect_raises_response_error_on_schema_mismatch() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # Wrong key — schema requires "entities".
        return httpx.Response(
            200, json=_chat_completion('{"results":[{"type":"NAME","text":"x"}]}')
        )

    with pytest.raises(LLMResponseError, match="schema"):
        _client(handler).detect_identifiers("x", system_prompt="x")


def test_detect_raises_response_error_on_unknown_entity_type() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=_chat_completion('{"entities":[{"type":"SSN","text":"x"}]}')
        )

    with pytest.raises(LLMResponseError):
        _client(handler).detect_identifiers("x", system_prompt="x")


def test_detect_raises_connection_error_on_4xx() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="unauthorized")

    with pytest.raises(LLMConnectionError):
        _client(handler).detect_identifiers("x", system_prompt="x")
