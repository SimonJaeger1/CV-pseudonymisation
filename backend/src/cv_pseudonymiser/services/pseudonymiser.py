"""Slot-replacement pipeline.

The detector hands back non-overlapping identifier spans (real LLM in
production, deterministic mock in tests). We splice those into typed slots
like ``[NAME_<applicant_id>]`` and emit the mapping rows that go into the
lookup table.

Splicing walks back-to-front so earlier offsets stay valid as later spans
are replaced — that's what avoids the LLM-rewrites-the-text failure mode.
"""

from __future__ import annotations

from collections.abc import Callable

from ..models import EntityType, IdentifierEntity
from ..models.applicant import Applicant, IdentifierMapping

Detector = Callable[[str], list[IdentifierEntity]]


def slot_for(entity_type: EntityType, applicant_id: int) -> str:
    return f"[{entity_type.value}_{applicant_id}]"


def pseudonymise(
    text: str,
    *,
    applicant_id: int,
    source_filename: str,
    detect: Detector,
) -> Applicant:
    entities = sorted(detect(text), key=lambda e: e.start)

    # Detector is supposed to hand us non-overlapping spans; fail loudly
    # if it doesn't, rather than silently mangle the pseudonymised text.
    for prev, nxt in zip(entities, entities[1:]):
        if prev.end > nxt.start:
            raise ValueError(
                f"overlapping detected entities: {prev} and {nxt} (detector bug)"
            )

    # Splice from the back so earlier offsets stay valid.
    pseudonymised_chars = list(text)
    for entity in reversed(entities):
        pseudonymised_chars[entity.start : entity.end] = list(
            slot_for(entity.type, applicant_id)
        )

    pseudonymised_text = "".join(pseudonymised_chars)

    # One mapping row per unique (slot, value). The locator returns one
    # entity per occurrence, so footer / page-header copies all get
    # spliced — but they share a value, and one row per occurrence would
    # duplicate rows and trip the manual-extend ambiguity guard. Dedup
    # on (slot, value); the first occurrence wins as the canonical text.
    # Whitespace variants of the same logical name yield separate rows,
    # which matches the round-trip semantics.
    seen_keys: set[tuple[str, str]] = set()
    identifiers: list[IdentifierMapping] = []
    for entity in entities:
        slot = slot_for(entity.type, applicant_id)
        key = (slot, entity.text)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        identifiers.append(
            IdentifierMapping(type=entity.type, slot=slot, value=entity.text)
        )

    return Applicant(
        pseudonym_id=applicant_id,
        source_filename=source_filename,
        pseudonymised_text=pseudonymised_text,
        identifiers=identifiers,
    )
