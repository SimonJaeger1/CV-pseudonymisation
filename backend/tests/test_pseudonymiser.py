"""Slot-replacement pipeline."""

from __future__ import annotations

from cv_pseudonymiser.models import EntityType, IdentifierEntity
from cv_pseudonymiser.services.llm_mock import detect_identifiers
from cv_pseudonymiser.services.pseudonymiser import pseudonymise


def _detect_static(spans: list[IdentifierEntity]):
    return lambda _text: spans


def test_slot_replacement_preserves_non_identifier_text() -> None:
    text = "Name: Anna Schmidt, geb. 12.03.1991."
    spans = [
        IdentifierEntity(type=EntityType.NAME, text="Anna Schmidt", start=6, end=18),
        IdentifierEntity(type=EntityType.DOB, text="12.03.1991", start=25, end=35),
    ]
    result = pseudonymise(text, applicant_id=1, source_filename="x.pdf", detect=_detect_static(spans))
    assert result.pseudonymised_text == "Name: [NAME_1], geb. [DOB_1]."
    assert {(m.type, m.value) for m in result.identifiers} == {
        (EntityType.NAME, "Anna Schmidt"),
        (EntityType.DOB, "12.03.1991"),
    }


def test_slot_replacement_uses_per_applicant_id() -> None:
    text = "Anna"
    spans = [IdentifierEntity(type=EntityType.NAME, text="Anna", start=0, end=4)]
    a = pseudonymise(text, applicant_id=7, source_filename="a.pdf", detect=_detect_static(spans))
    assert a.pseudonymised_text == "[NAME_7]"


def test_mock_detector_finds_all_five_categories() -> None:
    text = (
        "Name              Anna Schmidt\n"
        "Geburtsdatum      12.03.1991\n"
        "Adresse           Wiener Straße 5, 1020 Wien\n"
        "E-Mail            anna@example.at\n"
        "Telefon           +43 660 1234567\n"
    )
    types = {ent.type for ent in detect_identifiers(text)}
    assert types == {
        EntityType.NAME,
        EntityType.DOB,
        EntityType.ADDRESS,
        EntityType.EMAIL,
        EntityType.PHONE,
    }


def test_mock_detector_does_not_treat_year_range_as_phone() -> None:
    text = "2020-2024 Senior Engineer at ACME GmbH"
    assert detect_identifiers(text) == []


def test_pseudonymiser_splices_every_occurrence_with_one_mapping_row() -> None:
    """N occurrences of the same value (heading + page-1 footer +
    page-2 footer) must all become slots in the text, but the mapping
    table holds exactly one row per (slot, value) — re-identification
    can return the value unambiguously, and the "exactly one row per
    slot" extend-invariant still holds for the common case.
    """

    text = (
        "Anna Musterfrau\n"
        "...body...\n"
        "Anna Musterfrau; page 1\n"
        "Anna Musterfrau; page 2\n"
    )
    spans = [
        IdentifierEntity(type=EntityType.NAME, text="Anna Musterfrau", start=0, end=15),
        IdentifierEntity(type=EntityType.NAME, text="Anna Musterfrau", start=27, end=42),
        IdentifierEntity(type=EntityType.NAME, text="Anna Musterfrau", start=51, end=66),
    ]

    result = pseudonymise(
        text, applicant_id=1, source_filename="x.pdf", detect=_detect_static(spans),
    )

    # Every occurrence is a slot in the pseudonymised text.
    assert result.pseudonymised_text.count("[NAME_1]") == 3
    assert "Anna Musterfrau" not in result.pseudonymised_text
    # But the mapping table has one row.
    assert len(result.identifiers) == 1
    only = result.identifiers[0]
    assert only.slot == "[NAME_1]"
    assert only.value == "Anna Musterfrau"


def test_pseudonymiser_keeps_distinct_values_under_same_slot() -> None:
    """Two genuinely different values for the same type and applicant
    (e.g. "Anna Musterfrau" + "Dr.in rer.nat. Anna Musterfrau") yield
    two mapping rows. The manual-extend ambiguity guard already handles
    this case defensively.
    """

    text = "Dr.in rer.nat. Anna Musterfrau bla Anna Musterfrau bla."
    spans = [
        IdentifierEntity(
            type=EntityType.NAME,
            text="Dr.in rer.nat. Anna Musterfrau",
            start=0,
            end=30,
        ),
        IdentifierEntity(
            type=EntityType.NAME,
            text="Anna Musterfrau",
            start=35,
            end=50,
        ),
    ]

    result = pseudonymise(
        text, applicant_id=1, source_filename="x.pdf", detect=_detect_static(spans),
    )

    values = {m.value for m in result.identifiers}
    assert values == {"Dr.in rer.nat. Anna Musterfrau", "Anna Musterfrau"}
    assert all(m.slot == "[NAME_1]" for m in result.identifiers)
