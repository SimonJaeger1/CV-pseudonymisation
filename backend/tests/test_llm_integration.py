"""Opt-in integration test against a live local Ollama (or any OpenAI-compatible endpoint).

This test is **skipped unless** the environment specifies the endpoint::

    OLLAMA_BASE_URL=http://localhost:11434/v1 \
    OLLAMA_MODEL=gemma2:2b \
    .venv/bin/python -m pytest tests/test_llm_integration.py -v

It is not part of the default pytest run because:
  * it depends on an external service (Ollama with a pulled model);
  * inference latency dominates the test (a few seconds per run).

Use it manually when iterating on the prompt or the JSON-mode behaviour of a
new model. The thesis evaluation harness (phase 6) reuses the same fixtures.
"""

from __future__ import annotations

import os

import pytest

from cv_pseudonymiser.models import EntityType
from cv_pseudonymiser.services.llm_client import LLMConnectionError, OpenAICompatibleClient
from cv_pseudonymiser.services.llm_detect import detect_identifiers_via_llm
from cv_pseudonymiser.services.pdf_extract import extract_text


_BASE_URL = os.environ.get("OLLAMA_BASE_URL")
_MODEL = os.environ.get("OLLAMA_MODEL")

pytestmark = pytest.mark.skipif(
    not (_BASE_URL and _MODEL),
    reason="Set OLLAMA_BASE_URL and OLLAMA_MODEL to run the live integration test.",
)


@pytest.fixture(scope="module")
def live_client() -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        base_url=_BASE_URL,
        model=_MODEL,
        api_key=os.environ.get("OLLAMA_API_KEY"),
        timeout=180.0,
    )


def test_live_models_endpoint_lists_configured_model(live_client) -> None:
    try:
        models = live_client.list_models()
    except LLMConnectionError as exc:
        pytest.fail(f"could not reach {_BASE_URL}: {exc}")
    assert _MODEL in models, (
        f"OLLAMA_MODEL={_MODEL!r} not present on the server. Available: {models}"
    )


def test_live_detector_finds_all_five_identifiers_in_clean_cv(
    live_client, cv_pdfs
) -> None:
    """Group-A fixture (all 5 identifiers present) should round-trip cleanly."""

    with cv_pdfs["A1_anna_schmidt.pdf"].open("rb") as fh:
        text = extract_text(fh)

    entities = detect_identifiers_via_llm(text, client=live_client)

    types_found = {e.type for e in entities}
    expected = {
        EntityType.NAME,
        EntityType.DOB,
        EntityType.ADDRESS,
        EntityType.EMAIL,
        EntityType.PHONE,
    }
    missing = expected - types_found
    assert not missing, (
        f"model {_MODEL!r} missed {sorted(t.value for t in missing)}. "
        f"Found: {[(e.type.value, e.text) for e in entities]}"
    )

    # Every located span must reference an actual substring of the source.
    for e in entities:
        assert text[e.start : e.end] == e.text, (
            f"locator/spans inconsistent for {e}"
        )
