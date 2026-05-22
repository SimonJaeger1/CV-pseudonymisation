"""Deterministic fake detector — tests only.

Production uses :mod:`llm_detect`; this exists so the API tests can run the
full upload → detect → replace → export roundtrip without a real model.
Line-based parsing of the synthetic German tabular CV layout from the test
fixtures, plus narrow regex fallbacks for emails, phone numbers, and DOBs.
Output uses the same ``IdentifierEntity`` schema as the real detector.
"""

from __future__ import annotations

import re

from ..models import EntityType, IdentifierEntity

# German CV labels we recognise on a line. Order matters only for the
# documentation; matching is deterministic per label.
_LABELS: list[tuple[EntityType, re.Pattern[str]]] = [
    (EntityType.NAME, re.compile(r"^\s*Name\b\s*[:\t]?\s*(.+?)\s*$", re.MULTILINE)),
    (EntityType.DOB, re.compile(r"^\s*(?:Geburtsdatum|Geboren am|Geb\.)\s*[:\t]?\s*(.+?)\s*$", re.MULTILINE)),
    (EntityType.ADDRESS, re.compile(r"^\s*(?:Adresse|Anschrift|Wohnort)\s*[:\t]?\s*(.+?)\s*$", re.MULTILINE)),
    (EntityType.EMAIL, re.compile(r"^\s*E-?Mail\b\s*[:\t]?\s*(.+?)\s*$", re.MULTILINE)),
    (EntityType.PHONE, re.compile(r"^\s*(?:Telefon|Tel\.|Mobil|Handy)\s*[:\t]?\s*(.+?)\s*$", re.MULTILINE)),
]

# Free-text fallbacks for identifiers that appear without a label. Strict by
# design so this stays useful as a UI demo, not a misleading recogniser.
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_DOB_RE = re.compile(r"\b\d{1,2}[./]\d{1,2}[./]\d{4}\b")
# Phone: must start with '+' or '0' and contain at least 7 digits; common
# separators allowed. Avoids matching things like '2020-2024'.
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s\-./]?)\d(?:[\s\-./]?\d){5,}(?!\w)"
    r"|(?<!\w)0\d(?:[\s\-./]?\d){5,}(?!\w)"
)


def _resolve_capture_span(match: re.Match[str], group: int = 1) -> tuple[int, int]:
    """Return (start, end) of `group` within the original text."""

    return match.start(group), match.end(group)


def _add_if_free(
    found: list[IdentifierEntity],
    claimed: list[tuple[int, int]],
    entity_type: EntityType,
    text: str,
    start: int,
    end: int,
) -> None:
    if start >= end:
        return
    if any(s < end and start < e for s, e in claimed):
        return
    claimed.append((start, end))
    found.append(IdentifierEntity(type=entity_type, text=text, start=start, end=end))


def detect_identifiers(text: str) -> list[IdentifierEntity]:
    """Find non-overlapping identifier spans in `text`."""

    claimed: list[tuple[int, int]] = []
    found: list[IdentifierEntity] = []

    # Pass 1: labelled CV lines (Name, Geburtsdatum, Adresse, E-Mail, Telefon).
    for entity_type, pattern in _LABELS:
        for match in pattern.finditer(text):
            value = match.group(1).strip()
            if not value:
                continue
            # Use the value's actual position in the text, not the whole match,
            # so that the slot replaces only the right-hand side of the line.
            start = text.find(value, match.start(1))
            if start == -1:
                continue
            end = start + len(value)
            _add_if_free(found, claimed, entity_type, value, start, end)

    # Pass 2: free-text fallbacks for the same five categories.
    for match in _EMAIL_RE.finditer(text):
        s, e = match.span()
        _add_if_free(found, claimed, EntityType.EMAIL, match.group(0), s, e)

    for match in _PHONE_RE.finditer(text):
        s, e = match.span()
        _add_if_free(found, claimed, EntityType.PHONE, match.group(0), s, e)

    for match in _DOB_RE.finditer(text):
        s, e = match.span()
        _add_if_free(found, claimed, EntityType.DOB, match.group(0), s, e)

    found.sort(key=lambda ent: ent.start)
    return found
