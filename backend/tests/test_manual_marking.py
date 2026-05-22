"""Manual PII marking endpoint.

Covers the happy path (slot spliced into the pseudonymised text and a new
identifier row written) plus the rejection cases the user can hit in the UI:
empty / out-of-bounds spans and selections that overlap an existing slot.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


CAMPAIGN = "manual-mark-camp"


def _seed_one_applicant(c: TestClient, *, source_filename: str = "src.pdf") -> int:
    """Drop one applicant directly into the store, bypassing PDF + LLM.

    Gives the test a known pseudonymised_text to mark up so the assertions
    don't depend on the mock detector's output.
    """

    from cv_pseudonymiser.models import EntityType
    from cv_pseudonymiser.models.applicant import Applicant
    from cv_pseudonymiser.services.store import get_store

    store = get_store()
    store.create(CAMPAIGN, "Manual mark")
    applicant = Applicant(
        pseudonym_id=1,
        source_filename=source_filename,
        # Has [NAME_1] already from a hypothetical earlier LLM pass; the phone
        # number is what the LLM missed and the user will mark by hand.
        pseudonymised_text="Lebenslauf\n[NAME_1]\nTel +43 660 1234567\n",
        identifiers=[],
    )
    store.add_applicant(CAMPAIGN, applicant)
    # Sanity: confirm the seeded text is what we expect to slice into.
    seeded = store.list_applicants(CAMPAIGN)[0]
    assert "[NAME_1]" in seeded.pseudonymised_text
    return 1


def test_manual_mark_happy_path(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_one_applicant(c)

    text = c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["pseudonymised_text"]
    needle = "+43 660 1234567"
    start = text.index(needle)
    end = start + len(needle)

    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "PHONE", "start": start, "end": end},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["pseudonym_id"] == pid
    assert "[PHONE_1]" in body["pseudonymised_text"]
    assert needle not in body["pseudonymised_text"]
    # Identifier row was written with the original value preserved.
    phones = [i for i in body["identifiers"] if i["type"] == "PHONE"]
    assert len(phones) == 1
    assert phones[0]["value"] == needle
    assert phones[0]["slot"] == "[PHONE_1]"


def test_manual_mark_rejects_overlap_with_existing_slot(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_one_applicant(c)
    text = c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["pseudonymised_text"]
    name_start = text.index("[NAME_1]")
    # Span deliberately straddles the [NAME_1] slot.
    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "NAME", "start": name_start - 1, "end": name_start + 4},
    )
    assert r.status_code == 400
    assert "overlap" in r.json()["detail"].lower()


def test_manual_mark_rejects_empty_span(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_one_applicant(c)
    # Whitespace-only span.
    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "PHONE", "start": 0, "end": 1},  # "L" — not really empty
    )
    # That one's not whitespace; instead pick the newline at index 10.
    text = c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["pseudonymised_text"]
    nl = text.index("\n")
    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "PHONE", "start": nl, "end": nl + 1},
    )
    assert r.status_code == 400
    assert "empty" in r.json()["detail"].lower() or "whitespace" in r.json()["detail"].lower()


def test_manual_mark_rejects_out_of_bounds(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_one_applicant(c)
    text = c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["pseudonymised_text"]
    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "PHONE", "start": 0, "end": len(text) + 50},
    )
    assert r.status_code == 400
    assert "bounds" in r.json()["detail"].lower()


def test_manual_mark_rejects_inverted_offsets(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_one_applicant(c)
    # Pydantic's Field(ge=1) on `end` already enforces end >= 1; we hit the
    # service-layer "end must be > start" guard with start >= end and end > 0.
    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "PHONE", "start": 5, "end": 3},
    )
    assert r.status_code == 400


def test_manual_mark_unknown_pseudonym_id_is_404(unlocked_client: TestClient) -> None:
    c = unlocked_client
    _seed_one_applicant(c)
    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/99/manual-identifier",
        json={"type": "PHONE", "start": 0, "end": 5},
    )
    assert r.status_code == 404


def test_manual_mark_unknown_campaign_is_404(unlocked_client: TestClient) -> None:
    c = unlocked_client
    r = c.post(
        "/api/campaigns/does-not-exist/applicants/1/manual-identifier",
        json={"type": "PHONE", "start": 0, "end": 5},
    )
    assert r.status_code == 404


# --- extend slot ----------------------------------------------------------


def _seed_with_llm_name(c: TestClient) -> int:
    """Seed an applicant whose pseudonymised text already has [NAME_1] in it
    plus one matching identifier row written as if the LLM had detected it."""

    from cv_pseudonymiser.models import EntityType
    from cv_pseudonymiser.models.applicant import Applicant, IdentifierMapping
    from cv_pseudonymiser.services.store import get_store

    store = get_store()
    store.create(CAMPAIGN, "Extend test")
    applicant = Applicant(
        pseudonym_id=1,
        source_filename="src.pdf",
        # The literal ", BSc." is what the user will fold into [NAME_1].
        pseudonymised_text="Name: [NAME_1], BSc.\nTel +43 123\n",
        identifiers=[
            IdentifierMapping(
                type=EntityType.NAME,
                slot="[NAME_1]",
                value="Simon Jäger",
                is_manual=False,
            ),
        ],
    )
    store.add_applicant(CAMPAIGN, applicant)
    return 1


def test_extend_slot_happy_path(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_with_llm_name(c)
    text = c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["pseudonymised_text"]
    slot_start = text.index("[NAME_1]")
    suffix_end = text.index(".", slot_start) + 1  # include the dot in ", BSc."

    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "NAME", "start": slot_start, "end": suffix_end},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    # Literal ", BSc." was absorbed; the slot stays in place exactly once.
    assert "[NAME_1]" in body["pseudonymised_text"]
    assert ", BSc." not in body["pseudonymised_text"]
    name_rows = [i for i in body["identifiers"] if i["type"] == "NAME"]
    assert len(name_rows) == 1
    assert name_rows[0]["value"] == "Simon Jäger, BSc."
    assert name_rows[0]["is_manual"] is True


def test_extend_slot_rejects_mismatched_type(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_with_llm_name(c)
    text = c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["pseudonymised_text"]
    slot_start = text.index("[NAME_1]")
    suffix_end = text.index(".", slot_start) + 1
    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "PHONE", "start": slot_start, "end": suffix_end},
    )
    assert r.status_code == 400
    assert "matching button" in r.json()["detail"].lower() or "type" in r.json()["detail"].lower()


def test_extend_slot_rejects_partial_overlap(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_with_llm_name(c)
    text = c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["pseudonymised_text"]
    slot_start = text.index("[NAME_1]")
    # Selection starts inside the slot — that's a partial overlap, not an extension.
    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "NAME", "start": slot_start + 2, "end": text.index(".", slot_start) + 1},
    )
    assert r.status_code == 400
    assert "partially overlaps" in r.json()["detail"].lower()


def test_extend_slot_exact_slot_is_rejected(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_with_llm_name(c)
    text = c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["pseudonymised_text"]
    slot_start = text.index("[NAME_1]")
    slot_end = slot_start + len("[NAME_1]")
    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "NAME", "start": slot_start, "end": slot_end},
    )
    assert r.status_code == 400
    assert "nothing to extend" in r.json()["detail"].lower()


def test_extend_slot_rejects_ambiguous(unlocked_client: TestClient) -> None:
    """Two NAME rows share [NAME_1] — extension can't pick which to grow."""

    from cv_pseudonymiser.models import EntityType
    from cv_pseudonymiser.models.applicant import Applicant, IdentifierMapping
    from cv_pseudonymiser.services.store import get_store

    store = get_store()
    store.create(CAMPAIGN, "Ambig test")
    store.add_applicant(
        CAMPAIGN,
        Applicant(
            pseudonym_id=1,
            source_filename="src.pdf",
            pseudonymised_text="Lebenslauf [NAME_1], BSc.\nLater again [NAME_1]\n",
            identifiers=[
                IdentifierMapping(type=EntityType.NAME, slot="[NAME_1]", value="A One"),
                IdentifierMapping(type=EntityType.NAME, slot="[NAME_1]", value="B Two"),
            ],
        ),
    )
    text = (
        unlocked_client.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0][
            "pseudonymised_text"
        ]
    )
    first_slot_start = text.index("[NAME_1]")
    suffix_end = text.index(".", first_slot_start) + 1
    r = unlocked_client.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/1/manual-identifier",
        json={"type": "NAME", "start": first_slot_start, "end": suffix_end},
    )
    assert r.status_code == 400
    assert "ambiguous" in r.json()["detail"].lower()


# --- undo manual mark -----------------------------------------------------


def test_undo_manual_mark_happy_path(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_one_applicant(c)
    text = c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["pseudonymised_text"]
    needle = "+43 660 1234567"
    start = text.index(needle)
    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "PHONE", "start": start, "end": start + len(needle)},
    )
    assert r.status_code == 200
    new_phone = next(
        i for i in r.json()["identifiers"] if i["type"] == "PHONE" and i["is_manual"]
    )

    # Undo: DELETE the row, expect the original text back.
    r = c.delete(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/identifiers/{new_phone['id']}"
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert needle in body["pseudonymised_text"]
    assert "[PHONE_1]" not in body["pseudonymised_text"]
    assert all(i["type"] != "PHONE" for i in body["identifiers"])


def test_undo_refuses_llm_detected_row(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_with_llm_name(c)
    name_row = next(
        i for i in c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["identifiers"]
        if i["type"] == "NAME"
    )
    assert name_row["is_manual"] is False
    r = c.delete(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/identifiers/{name_row['id']}"
    )
    assert r.status_code == 400
    assert "manual" in r.json()["detail"].lower()


def test_undo_unknown_identifier_is_404(unlocked_client: TestClient) -> None:
    c = unlocked_client
    pid = _seed_one_applicant(c)
    r = c.delete(f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/identifiers/9999")
    assert r.status_code == 404


def test_undo_after_extend_restores_full_extended_value(unlocked_client: TestClient) -> None:
    """Extension flips is_manual=1 on the row, so undo of the extended row
    restores the full extended value (LLM-detected substring + literal)."""

    c = unlocked_client
    pid = _seed_with_llm_name(c)
    text = c.get(f"/api/campaigns/{CAMPAIGN}/applicants").json()[0]["pseudonymised_text"]
    slot_start = text.index("[NAME_1]")
    suffix_end = text.index(".", slot_start) + 1

    r = c.post(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/manual-identifier",
        json={"type": "NAME", "start": slot_start, "end": suffix_end},
    )
    assert r.status_code == 200
    extended_row = next(
        i for i in r.json()["identifiers"] if i["type"] == "NAME" and i["is_manual"]
    )

    r = c.delete(
        f"/api/campaigns/{CAMPAIGN}/applicants/{pid}/identifiers/{extended_row['id']}"
    )
    assert r.status_code == 200
    body = r.json()
    assert "Simon Jäger, BSc." in body["pseudonymised_text"]
    assert "[NAME_1]" not in body["pseudonymised_text"]
    assert all(i["type"] != "NAME" for i in body["identifiers"])
