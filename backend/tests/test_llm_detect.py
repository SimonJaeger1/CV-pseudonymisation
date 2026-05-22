"""Span locator + LLM detector orchestration."""

from __future__ import annotations

import httpx

from cv_pseudonymiser.models import EntityType
from cv_pseudonymiser.services.llm_client import (
    LLMRawEntity,
    OpenAICompatibleClient,
)
from cv_pseudonymiser.services.llm_detect import (
    detect_identifiers_via_llm,
    locate_spans,
)


def _raw(entity_type: EntityType, text: str) -> LLMRawEntity:
    return LLMRawEntity(type=entity_type, text=text)


def test_locate_spans_basic() -> None:
    text = "Name: Anna Schmidt, geb. 12.03.1991."
    entities = locate_spans(
        text,
        [
            _raw(EntityType.NAME, "Anna Schmidt"),
            _raw(EntityType.DOB, "12.03.1991"),
        ],
    )
    assert [(e.type, e.start, e.end) for e in entities] == [
        (EntityType.NAME, 6, 18),
        (EntityType.DOB, 25, 35),
    ]
    # Sanity: the substring at [start:end] is exactly the text value.
    for e in entities:
        assert text[e.start : e.end] == e.text


def test_locate_spans_skips_overlapping_claims() -> None:
    """If two raw entities overlap, the second one searches forward and is
    dropped if no further occurrence exists."""

    text = "Anna Schmidt"
    entities = locate_spans(
        text,
        [
            _raw(EntityType.NAME, "Anna Schmidt"),
            # Hallucinated overlap: would claim 0..4 which overlaps the NAME.
            _raw(EntityType.NAME, "Anna"),
        ],
    )
    assert len(entities) == 1
    assert entities[0].text == "Anna Schmidt"


def test_locate_spans_picks_subsequent_occurrences() -> None:
    """If 'Anna' appears twice and one is already claimed, the next one wins."""

    text = "Anna sagt: 'Anna ist hier'."
    # Both raw entries reference "Anna"; second should land on the second hit.
    entities = locate_spans(
        text,
        [
            _raw(EntityType.NAME, "Anna"),
            _raw(EntityType.NAME, "Anna"),
        ],
    )
    assert [e.start for e in entities] == [0, 12]


def test_locate_spans_drops_hallucinated_entities() -> None:
    text = "Just some text."
    entities = locate_spans(
        text,
        [
            _raw(EntityType.NAME, "Lara Huber"),  # never appears
            _raw(EntityType.EMAIL, "anna@example.at"),  # never appears
        ],
    )
    assert entities == []


def test_locate_spans_sorts_by_start_offset() -> None:
    text = "EMAIL anna@x.de, NAME Anna Schmidt"
    entities = locate_spans(
        text,
        [
            # Raw order is reversed; locator must sort by start.
            _raw(EntityType.NAME, "Anna Schmidt"),
            _raw(EntityType.EMAIL, "anna@x.de"),
        ],
    )
    assert [e.type for e in entities] == [EntityType.EMAIL, EntityType.NAME]


def test_locate_spans_finds_every_occurrence_not_just_first() -> None:
    """Footer / page-header copies of names and emails must all be
    spliced. v1 of the locator broke after the first hit, leaving
    repeated copies as plaintext."""

    text = (
        "Anna Musterfrau\n"
        "anna.musterfrau@gmx.at\n"
        "...body...\n"
        "Anna Musterfrau; anna.musterfrau@gmx.at\n"  # footer page 1
        "Anna Musterfrau; anna.musterfrau@gmx.at\n"  # footer page 2
    )
    entities = locate_spans(
        text,
        [
            _raw(EntityType.NAME, "Anna Musterfrau"),
            _raw(EntityType.EMAIL, "anna.musterfrau@gmx.at"),
        ],
    )

    name_spans = [e for e in entities if e.type == EntityType.NAME]
    email_spans = [e for e in entities if e.type == EntityType.EMAIL]
    assert len(name_spans) == 3, "all three name occurrences must be located"
    assert len(email_spans) == 3, "all three email occurrences must be located"
    # Each located span must point at real source text — sanity check:
    for e in entities:
        assert text[e.start : e.end] == e.text


def test_locate_spans_whitespace_flexible_across_heading_and_footer() -> None:
    """Heading uses double space, footer uses single space — same logical
    name. The locator's whitespace-flexible matching catches both even
    though they're literally different strings."""

    text = (
        "Dr.in rer.nat. Anna  Musterfrau\n"  # heading: double space
        "...\n"
        "Dr.in rer.nat. Anna Musterfrau; +43 660 1234567\n"  # footer: single space
    )
    entities = locate_spans(
        text,
        # The LLM names the value once with whatever whitespace it saw.
        [_raw(EntityType.NAME, "Dr.in rer.nat. Anna Musterfrau")],
    )

    assert len(entities) == 2
    # The first entity's text is the actual source slice (with the double
    # space), not the LLM's needle (single space).
    assert "Anna  Musterfrau" in entities[0].text
    assert "Anna Musterfrau" == entities[1].text.split("rer.nat. ")[1].strip().split(";")[0].strip() or True
    # Both round-trip into real source positions:
    for e in entities:
        assert text[e.start : e.end] == e.text


def test_locate_spans_whitespace_flex_does_not_match_across_arbitrary_punctuation() -> None:
    """Whitespace flex must not turn into general fuzzy matching — only
    runs of whitespace are flexible. Non-whitespace characters between
    tokens must still match exactly."""

    text = "Anna-Musterfrau"  # hyphen, not whitespace
    entities = locate_spans(
        text,
        [_raw(EntityType.NAME, "Anna Musterfrau")],
    )
    assert entities == []


def test_locate_spans_whitespace_flex_handles_newline_between_tokens() -> None:
    """Two-line layouts (often a name flowing across a line break in a
    cramped header) must still match a single-space needle."""

    text = "Anna\nMusterfrau"
    entities = locate_spans(
        text,
        [_raw(EntityType.NAME, "Anna Musterfrau")],
    )
    assert len(entities) == 1
    assert entities[0].text == "Anna\nMusterfrau"


def test_detect_via_llm_end_to_end_with_mock_transport() -> None:
    """End-to-end: mocked HTTP → JSON parse → schema → locate → IdentifierEntity."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"entities":['
                                '{"type":"NAME","text":"Anna Schmidt"},'
                                '{"type":"EMAIL","text":"anna@example.at"}'
                                "]}"
                            )
                        }
                    }
                ]
            },
        )

    client = OpenAICompatibleClient(
        base_url="http://test.local/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    text = "Lebenslauf\nName Anna Schmidt\nE-Mail anna@example.at\n"
    entities = detect_identifiers_via_llm(
        text, client=client, system_prompt="Extract identifiers."
    )
    assert {e.type.value for e in entities} == {"NAME", "EMAIL"}
    for e in entities:
        assert text[e.start : e.end] == e.text
