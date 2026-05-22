"""PDF text extraction."""

from __future__ import annotations

import io

import pytest

from cv_pseudonymiser.services.llm_mock import detect_identifiers
from cv_pseudonymiser.services.pdf_extract import (
    EmptyPDFError,
    PDFExtractionError,
    extract_text,
    looks_like_pdf,
)

from .fixtures._build import CASES


def test_looks_like_pdf_signature() -> None:
    assert looks_like_pdf(b"%PDF-1.7\nfoo")
    assert not looks_like_pdf(b"PK\x03\x04")  # zip
    assert not looks_like_pdf(b"")


def test_extract_returns_label_lines_for_clean_cv(cv_pdfs) -> None:
    path = cv_pdfs["A1_anna_schmidt.pdf"]
    with path.open("rb") as fh:
        text = extract_text(fh)
    # Layout-preserving extraction keeps the "Label  Value" alignment, so the
    # label-line regexes in llm_mock still match.
    assert "Name" in text
    assert "Anna Schmidt" in text
    assert "Geburtsdatum" in text
    assert "12.03.1991" in text
    assert "@example.at" in text


@pytest.mark.parametrize(
    "filename,expected_types",
    [(case.filename, case.expected_present) for case in CASES],
)
def test_mock_detector_finds_expected_types_in_real_pdfs(
    cv_pdfs, filename, expected_types
) -> None:
    """Each fixture's ground-truth identifier set is detected end-to-end."""

    with cv_pdfs[filename].open("rb") as fh:
        text = extract_text(fh)
    detected = {ent.type.value for ent in detect_identifiers(text)}
    assert detected == expected_types, f"{filename}: expected {expected_types}, got {detected}"


def test_extract_rejects_non_pdf_bytes() -> None:
    with pytest.raises(PDFExtractionError, match="missing %PDF-"):
        extract_text(io.BytesIO(b"This is not a PDF."))


def test_extract_rejects_truncated_pdf() -> None:
    with pytest.raises(PDFExtractionError):
        extract_text(io.BytesIO(b"%PDF-1.4\n%truncated"))


def test_extract_flags_empty_pdf() -> None:
    """A PDF with no extractable text triggers EmptyPDFError, not silent success."""

    # Build the smallest valid PDF in-memory: one empty page, no content stream.
    # We use reportlab here rather than hand-crafting bytes so the test stays
    # robust against PDF-spec churn.
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.showPage()
    c.save()

    with pytest.raises(EmptyPDFError):
        extract_text(io.BytesIO(buf.getvalue()))
