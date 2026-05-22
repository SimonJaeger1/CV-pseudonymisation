"""PDF → text extraction for German tabular CVs.

``pdfplumber`` with layout-preserving extraction so the output keeps the
visual columns of the source PDF — that's what the LLM detector sees.

Image-only ("scanned") PDFs are out of scope for the prototype: we detect
them (no extractable characters) and surface a "skipped" reason to the
upload endpoint instead of running an embedded OCR.
"""

from __future__ import annotations

import io
from typing import BinaryIO

import pdfplumber

# ``layout=True`` emits whitespace that approximates the original glyph
# positions — that's what keeps tabular CV layouts aligned. Densities pinned
# to pdfplumber 0.11.x defaults so output stays deterministic across versions.
_EXTRACT_SETTINGS = {
    "layout": True,
    "x_density": 7.25,
    "y_density": 13.0,
}


# Minimum number of non-whitespace characters we require to call a PDF
# "extractable". Below this we treat it as scanned/image-only.
_MIN_CONTENT_CHARS = 30

# Hard cap on pages per uploaded PDF. CV PDFs are typically 1–5 pages; this is
# a generous ceiling and a defence against PDF-bomb DoS (a crafted PDF
# advertising thousands of pages can exhaust memory under layout=True).
_MAX_PAGES = 50


class PDFExtractionError(ValueError):
    """Raised when the bytes are not a valid PDF or pdfplumber cannot open them."""


class EmptyPDFError(PDFExtractionError):
    """Raised when the PDF parses but contains no extractable text (likely scanned)."""


class TooManyPagesError(PDFExtractionError):
    """Raised when the PDF has more pages than :data:`_MAX_PAGES`."""


def looks_like_pdf(raw: bytes) -> bool:
    """Cheap pre-check before invoking pdfplumber. PDF signature is ``%PDF-``."""

    return raw[:5] == b"%PDF-"


def extract_text(stream: BinaryIO) -> str:
    """Extract text from a PDF stream, returning a single string with page breaks.

    Pages are separated by a single ``\\n`` (pdfplumber already emits trailing
    newlines on each page). Trailing whitespace is stripped per page so the
    label-line regexes in :mod:`llm_mock` continue to match cleanly.
    """

    raw = stream.read()
    if not looks_like_pdf(raw):
        raise PDFExtractionError("not a PDF — missing %PDF- signature")

    pages: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            page_count = len(pdf.pages)
            if page_count > _MAX_PAGES:
                raise TooManyPagesError(
                    f"PDF has {page_count} pages — exceeds the {_MAX_PAGES}-page limit"
                )
            for page in pdf.pages:
                text = page.extract_text(**_EXTRACT_SETTINGS) or ""
                # pdfplumber's layout mode pads each line to the page width;
                # strip per-line trailing whitespace so downstream regexes
                # don't have to anchor on long runs of spaces.
                cleaned_lines = [line.rstrip() for line in text.splitlines()]
                cleaned = "\n".join(cleaned_lines).strip()
                if cleaned:
                    pages.append(cleaned)
    except PDFExtractionError:
        raise
    except Exception as exc:  # pdfplumber raises pdfminer-internal errors as bare Exception
        raise PDFExtractionError(f"failed to parse PDF: {exc}") from exc

    combined = "\n\n".join(pages)
    content_chars = sum(1 for c in combined if not c.isspace())
    if content_chars < _MIN_CONTENT_CHARS:
        raise EmptyPDFError(
            f"PDF parsed but contains only {content_chars} extractable characters — "
            "is it a scanned/image-only document?"
        )
    return combined
