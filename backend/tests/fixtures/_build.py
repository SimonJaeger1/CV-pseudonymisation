"""Generate synthetic German tabular CV PDFs for the test suite.

Three quality groups matching thesis §2.4:
  A) cleanly formatted, all five direct identifiers present;
  B) incomplete identifiers (some missing);
  C) unusual formatting (different label spelling, free-text address).

Run as a module to (re)generate fixtures::

    .venv/bin/python -m tests.fixtures._build

Or invoke :func:`ensure_fixtures` from a pytest fixture so they're cached
on first use. Fixtures are committed to the repo so CI doesn't need
reportlab; the rebuilder is here for reproducibility and future tweaks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont  # noqa: F401  — available if we add Unicode fonts later
from reportlab.pdfgen import canvas

FIXTURE_DIR = Path(__file__).resolve().parent
PDF_DIR = FIXTURE_DIR / "pdfs"


@dataclass(frozen=True)
class CVCase:
    """A synthetic CV: filename + ground-truth identifier values."""

    filename: str
    quality_group: str  # "A", "B", "C"
    name: str | None
    dob: str | None
    address: str | None
    email: str | None
    phone: str | None

    @property
    def expected_present(self) -> set[str]:
        return {
            label
            for label, value in (
                ("NAME", self.name),
                ("DOB", self.dob),
                ("ADDRESS", self.address),
                ("EMAIL", self.email),
                ("PHONE", self.phone),
            )
            if value
        }


CASES: list[CVCase] = [
    # --- Group A: cleanly formatted, all identifiers present ---------------
    CVCase(
        filename="A1_anna_schmidt.pdf",
        quality_group="A",
        name="Anna Schmidt",
        dob="12.03.1991",
        address="Wiener Strasse 5, 1020 Wien",
        email="anna.schmidt@example.at",
        phone="+43 660 1234567",
    ),
    # --- Group B: incomplete identifiers (no phone, no DOB) ----------------
    CVCase(
        filename="B1_markus_bauer.pdf",
        quality_group="B",
        name="Markus Bauer",
        dob=None,
        address="Mariahilfer Strasse 88, 1070 Wien",
        email="m.bauer@example.com",
        phone=None,
    ),
    # --- Group C: unusual labels (Geboren am, Wohnort, Mobil) --------------
    CVCase(
        filename="C1_lara_huber.pdf",
        quality_group="C",
        name="Lara Huber",
        dob="07.11.1988",
        address="Ringstrasse 12, 8010 Graz",
        email="lara.huber@uni-graz.at",
        phone="0664 9876543",
    ),
]


def _draw_clean_cv(c: canvas.Canvas, case: CVCase) -> None:
    """Group-A layout: tabular with ``Label<spaces>Value`` lines."""

    width, height = A4
    c.setFont("Helvetica-Bold", 16)
    c.drawString(60, height - 60, "Lebenslauf")

    c.setFont("Helvetica", 12)
    y = height - 110
    line_height = 22
    rows = [
        ("Name", case.name),
        ("Geburtsdatum", case.dob),
        ("Adresse", case.address),
        ("E-Mail", case.email),
        ("Telefon", case.phone),
    ]
    for label, value in rows:
        if value is None:
            continue
        c.drawString(60, y, label)
        c.drawString(220, y, value)
        y -= line_height

    y -= 10
    c.setFont("Helvetica-Bold", 13)
    c.drawString(60, y, "Berufserfahrung")
    y -= line_height
    c.setFont("Helvetica", 11)
    for line in (
        "2020-2024  Senior Software Engineer, ACME GmbH",
        "           Leitung eines Teams von funf Personen.",
        "2016-2020  Software Engineer, Beispiel AG",
    ):
        c.drawString(60, y, line)
        y -= line_height


def _draw_unusual_cv(c: canvas.Canvas, case: CVCase) -> None:
    """Group-C layout: alternative German labels, address split across lines."""

    width, height = A4
    c.setFont("Helvetica-Bold", 16)
    c.drawString(60, height - 60, "Curriculum Vitae")

    c.setFont("Helvetica", 12)
    y = height - 110
    line_height = 22
    rows = [
        ("Name", case.name),
        ("Geboren am", case.dob),
        ("Wohnort", case.address),
        ("E-Mail", case.email),
        ("Mobil", case.phone),
    ]
    for label, value in rows:
        if value is None:
            continue
        c.drawString(60, y, label)
        c.drawString(220, y, value)
        y -= line_height

    y -= 10
    c.setFont("Helvetica-Bold", 13)
    c.drawString(60, y, "Ausbildung")
    y -= line_height
    c.setFont("Helvetica", 11)
    for line in (
        "2010-2014  Universitat Graz, Bachelor Informatik",
        "2014-2016  TU Wien, Master Software Engineering",
    ):
        c.drawString(60, y, line)
        y -= line_height


def build_one(case: CVCase, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / case.filename
    c = canvas.Canvas(str(path), pagesize=A4)
    if case.quality_group == "C":
        _draw_unusual_cv(c, case)
    else:
        _draw_clean_cv(c, case)
    c.showPage()
    c.save()
    return path


def build_all(out_dir: Path = PDF_DIR) -> list[Path]:
    return [build_one(case, out_dir) for case in CASES]


def ensure_fixtures(out_dir: Path = PDF_DIR) -> list[Path]:
    """Build fixtures only if any are missing — cheap to call from pytest."""

    paths = [out_dir / case.filename for case in CASES]
    if all(p.is_file() for p in paths):
        return paths
    return build_all(out_dir)


if __name__ == "__main__":
    for path in build_all():
        print(f"wrote {path}")
