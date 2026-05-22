"""Coverage for the security/correctness hardening pass:

* :meth:`CampaignStore.add_applicant_atomic` allocates IDs sequentially (race fix).
* :class:`OpenAICompatibleClient` rejects unsafe endpoint URLs (SSRF guard).
* :func:`extract_text` rejects PDFs with too many pages (PDF-bomb defence).
* :func:`_parse_cloud_response` 400s on non-UTF-8 input.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cv_pseudonymiser.models import EntityType
from cv_pseudonymiser.models.applicant import Applicant, IdentifierMapping
from cv_pseudonymiser.services.llm_client import OpenAICompatibleClient
from cv_pseudonymiser.services.pdf_extract import (
    TooManyPagesError,
    _MAX_PAGES,
    extract_text,
)
from cv_pseudonymiser.services.store import get_store


def _build_applicant(pseudonym_id: int) -> Applicant:
    return Applicant(
        pseudonym_id=pseudonym_id,
        source_filename=f"file_{pseudonym_id}.pdf",
        pseudonymised_text=f"hello [NAME_{pseudonym_id}]",
        identifiers=[
            IdentifierMapping(type=EntityType.NAME, slot=f"[NAME_{pseudonym_id}]", value="Anna"),
        ],
    )


def test_add_applicant_atomic_assigns_sequential_ids(unlocked_client: TestClient) -> None:
    """Two consecutive atomic adds get consecutive IDs (no collision)."""

    unlocked_client.post("/api/campaigns", json={"id": "race-001", "name": "Race"})
    store = get_store()

    a1 = store.add_applicant_atomic("race-001", _build_applicant)
    a2 = store.add_applicant_atomic("race-001", _build_applicant)

    assert a1.pseudonym_id == 1
    assert a2.pseudonym_id == 2
    persisted = store.list_applicants("race-001")
    assert sorted(p.pseudonym_id for p in persisted) == [1, 2]


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://localhost/v1",
        "gopher://localhost/v1",
        "http://user:pw@example.com/v1",
        "https://:secret@example.com/v1",
        "http:///v1",  # no host
    ],
)
def test_llm_client_rejects_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        OpenAICompatibleClient(base_url=bad_url, model="gemma2:2b")


def test_llm_client_accepts_normal_url() -> None:
    OpenAICompatibleClient(base_url="http://localhost:11434/v1", model="gemma2:2b")
    OpenAICompatibleClient(base_url="https://gpu.example.com:8000/v1", model="gpt-oss-120b")


def test_pdf_extract_rejects_too_many_pages(tmp_path: Path) -> None:
    """Build an over-cap PDF in-memory and verify the cap fires."""

    from reportlab.pdfgen import canvas

    pdf_bytes_io = io.BytesIO()
    c = canvas.Canvas(pdf_bytes_io)
    for i in range(_MAX_PAGES + 1):
        c.drawString(100, 100, f"page {i}")
        c.showPage()
    c.save()
    pdf_bytes_io.seek(0)

    with pytest.raises(TooManyPagesError):
        extract_text(pdf_bytes_io)


def test_reidentify_rejects_non_utf8(unlocked_client: TestClient) -> None:
    unlocked_client.post("/api/campaigns", json={"id": "utf8-001", "name": "UTF8"})
    # Latin-1 encoded bytes that are not valid UTF-8 (0xff is never a UTF-8 lead byte)
    bad = b"applicant_id,verdict\n1,\xff\xfe\n"
    response = unlocked_client.post(
        "/api/campaigns/utf8-001/reidentify",
        files=[("cloud_response", ("results.csv", bad, "text/csv"))],
    )
    assert response.status_code == 400
    assert "UTF-8" in response.json()["detail"]
