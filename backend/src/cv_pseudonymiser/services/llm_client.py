"""OpenAI-compatible REST client for the LLM.

One ``httpx`` client targets every supported runtime: a local Ollama daemon
at ``/v1`` or any remote OpenAI-compatible inference server (vLLM / TGI /
SGLang). Only the base URL, model name, and optional bearer token differ
between profiles. Transport and decode failures become typed exceptions so
the upload endpoint can record them as per-file skip reasons.

Picking the active profile and the prompt belong to
``api/pseudonymise.py``'s detector dependency. Validating that
LLM-returned text actually appears in the source belongs to
:mod:`llm_detect`.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, ValidationError

from ..models import EntityType


_ALLOWED_SCHEMES = {"http", "https"}


def _validated_base_url(base_url: str) -> str:
    """Reject URLs that could exfiltrate credentials or talk to non-HTTP hosts.

    Defends against:
      * non-HTTP schemes (``file://``, ``gopher://``, ``ftp://``).
      * userinfo (``http://user:pw@host`` would echo the bearer token plus the
        embedded credentials to the host on every request).
      * missing host (e.g. ``http:///foo`` or ``http://?q=x``).

    Redirect-following is also disabled at the httpx client level so a
    compliant 302 cannot bounce the request from an allowed host to an
    internal one (cloud-metadata IPs, localhost services).
    """

    parts = urlsplit(base_url)
    if parts.scheme not in _ALLOWED_SCHEMES:
        raise ValueError(
            f"LLM endpoint scheme must be http or https, got {parts.scheme!r}"
        )
    if not parts.hostname:
        raise ValueError(f"LLM endpoint has no host: {base_url!r}")
    if parts.username or parts.password:
        raise ValueError(
            "LLM endpoint must not contain userinfo (user:password@host); "
            "configure the API key separately so it isn't echoed back to the host"
        )
    return base_url


class LLMClientError(RuntimeError):
    """Base class for everything raised by this module."""


class LLMConnectionError(LLMClientError):
    """Could not reach the LLM endpoint (DNS, refused, timeout, HTTP non-2xx)."""


class LLMResponseError(LLMClientError):
    """The HTTP request succeeded but the response is unusable.

    Examples: missing ``choices[0].message.content``, content is not JSON, or
    the JSON does not match :class:`LLMEntityListResponse`.
    """


class LLMRawEntity(BaseModel):
    """One identifier as returned by the LLM — type + verbatim text only.

    We deliberately do NOT request character offsets from the LLM (LLMs are
    unreliable at counting). The Python locator in :mod:`llm_detect`
    re-derives offsets by searching the source text.
    """

    type: EntityType
    text: str = Field(min_length=1)


class LLMEntityListResponse(BaseModel):
    """Pydantic schema enforced on the LLM's JSON output."""

    entities: list[LLMRawEntity]


class OpenAICompatibleClient:
    """Thin wrapper around the OpenAI-compatible REST surface.

    Usage::

        client = OpenAICompatibleClient(
            base_url="http://localhost:11434/v1",
            model="gemma2:2b",
            api_key=None,
        )
        models = client.list_models()
        entities = client.detect_identifiers(cv_text, system_prompt=PROMPT)
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        self._base_url = _validated_base_url(base_url).rstrip("/")
        self._model = model
        self._timeout = timeout
        self._headers: dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        # `transport` is the seam unit tests mount httpx.MockTransport on.
        self._transport = transport

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

    # -- public API --------------------------------------------------------

    def list_models(self) -> list[str]:
        """Call ``GET /v1/models``. Returns the list of model IDs."""

        with self._client() as c:
            try:
                response = c.get(f"{self._base_url}/models")
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise LLMConnectionError(
                    f"GET {self._base_url}/models failed: {exc}"
                ) from exc
        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"/models returned non-JSON body: {exc}") from exc

        def _extract(items: list) -> list[str]:
            ids: list[str] = []
            for m in items:
                if not isinstance(m, dict):
                    continue
                model_id = m.get("id")
                if model_id:
                    ids.append(str(model_id))
            return ids

        if isinstance(data, dict) and isinstance(data.get("data"), list):
            return _extract(data["data"])
        if isinstance(data, list):
            return _extract(data)
        raise LLMResponseError(f"unexpected /models payload shape: {type(data).__name__}")

    def detect_identifiers(
        self, text: str, *, system_prompt: str
    ) -> list[LLMRawEntity]:
        """Run the entity-extraction prompt and return the parsed entities.

        Raises :class:`LLMConnectionError` for transport / non-2xx; raises
        :class:`LLMResponseError` for any payload that does not validate
        against :class:`LLMEntityListResponse`.
        """

        body = self._build_chat_request(text=text, system_prompt=system_prompt)
        with self._client() as c:
            try:
                response = c.post(f"{self._base_url}/chat/completions", json=body)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise LLMConnectionError(
                    f"POST {self._base_url}/chat/completions failed: {exc}"
                ) from exc
        return _parse_chat_response(response.json())

    # -- internals ---------------------------------------------------------

    def _client(self) -> httpx.Client:
        kwargs: dict[str, Any] = {
            "headers": self._headers,
            "timeout": self._timeout,
            # Defence-in-depth: never follow redirects. Without this, a 302 from
            # the configured host could send the bearer token to an attacker's
            # host or to a cloud-metadata IP. (httpx already defaults to False
            # — pinned here to survive future default changes.)
            "follow_redirects": False,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs)

    def _build_chat_request(self, *, text: str, system_prompt: str) -> dict[str, Any]:
        # ``response_format={"type": "json_object"}`` is the OpenAI JSON-mode
        # flag. vLLM, SGLang, and Ollama (≥0.1.32) honour it; if a server
        # ignores it, the prompt itself still demands strict JSON output.
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
        }


def _parse_chat_response(payload: dict[str, Any]) -> list[LLMRawEntity]:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMResponseError(
            f"chat response missing choices[0].message.content: {payload!r}"
        ) from exc

    # Some servers wrap the JSON in ```json fences; tolerate that.
    cleaned = content.strip()
    if cleaned.startswith("```"):
        # strip first ``` (possibly ```json) and trailing ```
        first_newline = cleaned.find("\n")
        if first_newline != -1:
            cleaned = cleaned[first_newline + 1 :]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
        cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(
            f"LLM did not return valid JSON; first 120 chars: {cleaned[:120]!r}"
        ) from exc

    try:
        validated = LLMEntityListResponse.model_validate(parsed)
    except ValidationError as exc:
        raise LLMResponseError(f"LLM JSON did not match schema: {exc}") from exc

    return validated.entities
