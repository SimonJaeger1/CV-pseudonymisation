"""Reportlab-backed PDF renderer for the 30-CV evaluation dataset.

Reportlab is imported lazily inside each function so importing
``cv_pseudonymiser.eval`` (or its sibling :mod:`ground_truth`) does not
require the dev-extras to be installed. The eval harness loads ground
truth from disk; it never builds PDFs.

Two deliberate differences from ``tests/fixtures/_build.py``: TTF fonts
(DejaVuSans / DejaVuSans-Bold registered so umlauts render — the test
fixtures stay on Helvetica + ASCII transliteration to keep them
byte-identical), and deterministic PDF output (``invariant=1`` plus fixed
``setProducer`` / ``setCreator`` strings strip the timestamp and reportlab
version from the trailer, so a clean rebuild diffs to nothing).

Layouts (selected via ``case.render["layout"]``):

* ``"labeled-one-column"`` — Group A and Group B; standard German PII labels
  in the left column, value to the right (or right-aligned at the page
  margin if ``right_align_values=True``).
* ``"unlabeled-one-column"`` — Group C; identifier values stacked under the
  document header without ``Name:``/``Geburtsdatum:`` prefixes. The LLM
  must infer field types from value shape.
* ``"two-column"`` — Group C; left column carries the contact block (name +
  identifier values, no labels), right column carries the
  Berufserfahrung / Ausbildung / Fähigkeiten sections. pdfplumber's
  ``layout=True`` extraction interleaves the two columns by y-coordinate,
  matching the noisy reality of pdfplumber on real two-column CVs.
* ``"pii-header"`` — Group C; identifiers placed in a compact header band
  at the top of the page, sections fill the body below. Name as document
  title (no separate "Lebenslauf" header).
* ``"pii-footer"`` — Group C; identifiers placed in a compact footer band
  at the bottom of the page, sections fill the body above.
* ``"pii-header-footer"`` — Group C; name + DOB in the header band, contact
  details (address / email / phone) in the footer band.
* ``"academic-multipage"`` — Group C, real-Austrian-CV style; full
  academic title in the heading (``Dr.in rer.nat.``, ``Mag.a``,
  ``Univ.-Prof. Dr.``), a "Persönliche Daten" block with DOB + multi-line
  address + contact, then Berufserfahrung / Ausbildung / Fähigkeiten on
  one or more pages. **Each page carries a footer band repeating
  ``Name; Phone; Email; Seite N``.** Tests the locator's all-occurrences
  fix end-to-end.
* ``"sidebar"`` — Group C, Lara-Stachelbeere style; full-width title with
  comma-suffix degree (``Anna Musterfrau, MSc.``), left rail with
  section headers ``Kontakt`` / ``Persönliche Daten`` / ``Sprachen``,
  right column with the main sections. Single-page; pdfplumber's
  ``layout=True`` extraction interleaves the columns by y-coordinate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .ground_truth import Case, IDENTIFIER_FIELDS

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FONT_REGULAR = "DejaVuSans"
FONT_BOLD = "DejaVuSans-Bold"

#: Default German labels for Group A. Group B/C cases override individual
#: labels via ``case.render["labels"]``.
DEFAULT_LABELS: dict[str, str] = {
    "name": "Name",
    "dob": "Geburtsdatum",
    "address": "Adresse",
    "email": "E-Mail",
    "phone": "Telefon",
}

#: Order in which identifier rows / values are drawn. Stable across all
#: layouts so the visual layout is consistent.
ROW_ORDER: tuple[str, ...] = IDENTIFIER_FIELDS

#: Module-level flag so the TTFs are registered exactly once per process —
#: reportlab raises if the same name is registered twice.
_FONTS_REGISTERED = False


def _register_fonts() -> None:
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED:
        return
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    pdfmetrics.registerFont(TTFont(FONT_REGULAR, str(ASSETS_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, str(ASSETS_DIR / "DejaVuSans-Bold.ttf")))
    _FONTS_REGISTERED = True


#: Default non-identifier sections used when ``case.render["sections"]`` is
#: not provided. Year-range only (no DD.MM.YYYY date strings that the LLM
#: might mistake for DOBs and score as false positives that are dataset
#: artefacts rather than real model weaknesses).
DEFAULT_SECTIONS: tuple[dict, ...] = (
    {
        "header": "Berufserfahrung",
        "lines": (
            "2020–2024  Senior Software Engineer, ACME GmbH",
            "           Leitung eines Teams von fünf Personen.",
            "2016–2020  Software Engineer, Beispiel AG",
        ),
    },
)


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

LINE_HEIGHT = 22
LEFT_MARGIN = 60
RIGHT_MARGIN = 60  # subtracted from page width


def _draw_sections(c, sections, x: float, y: float, line_height: int = LINE_HEIGHT) -> float:  # noqa: ANN001
    """Draw a sequence of (header, lines) sections starting at ``y`` and
    return the y-coordinate after the last line.
    """

    for section in sections:
        y -= 10
        c.setFont(FONT_BOLD, 13)
        c.drawString(x, y, section["header"])
        y -= line_height
        c.setFont(FONT_REGULAR, 11)
        for line in section["lines"]:
            c.drawString(x, y, line)
            y -= line_height
    return y


def _identifier_pairs(case: Case, labels: dict[str, str]) -> list[tuple[str, str]]:
    """Return the list of (label, value) pairs for the identifiers that are
    actually present on this case. Group B's None values are skipped.
    """

    pairs: list[tuple[str, str]] = []
    for field_name in ROW_ORDER:
        value = getattr(case.identifiers, field_name)
        if value is None:
            continue
        pairs.append((labels[field_name], value))
    return pairs


# ---------------------------------------------------------------------------
# Layout: labeled-one-column (Group A + Group B)
# ---------------------------------------------------------------------------


def _draw_labeled_one_column(c, case: Case) -> None:  # noqa: ANN001
    from reportlab.lib.pagesizes import A4

    width, height = A4
    render = case.render

    header = render.get("header", "Lebenslauf")
    labels = {**DEFAULT_LABELS, **render.get("labels", {})}
    right_align = render.get("right_align_values", False)
    sections = render.get("sections", DEFAULT_SECTIONS)

    c.setFont(FONT_BOLD, 16)
    c.drawString(LEFT_MARGIN, height - 60, header)

    c.setFont(FONT_REGULAR, 12)
    y = height - 110
    value_x_left = 220
    value_x_right = width - RIGHT_MARGIN

    for field_name in ROW_ORDER:
        value = getattr(case.identifiers, field_name)
        if value is None:
            continue
        label = labels[field_name]
        c.drawString(LEFT_MARGIN, y, label)
        if right_align:
            c.drawRightString(value_x_right, y, value)
        else:
            c.drawString(value_x_left, y, value)
        y -= LINE_HEIGHT

    _draw_sections(c, sections, LEFT_MARGIN, y)


# ---------------------------------------------------------------------------
# Layout: unlabeled-one-column (Group C subset)
# ---------------------------------------------------------------------------


def _draw_unlabeled_one_column(c, case: Case) -> None:  # noqa: ANN001
    """Identifier values stacked below the document header with no labels.

    The document header is the applicant's name when ``render["name_as_header"]``
    is True; otherwise a fixed string from ``render["header"]`` (default
    "Lebenslauf"). Values appear as plain lines, one per row.
    """

    from reportlab.lib.pagesizes import A4

    width, height = A4
    render = case.render
    sections = render.get("sections", DEFAULT_SECTIONS)
    name_as_header = render.get("name_as_header", True)

    name_lines = render.get("name_lines")
    if name_as_header and case.identifiers.name:
        c.setFont(FONT_BOLD, 18)
        if name_lines:
            # Multi-line name rendering — each list element becomes its own
            # drawString. pdfplumber's layout=True extraction inserts a "\n"
            # between visual lines; the validator's _normalise_whitespace
            # joins them back, so the ground-truth name (single-space form)
            # still appears as a contiguous substring. Tests the LLM's
            # robustness to mid-name line wraps that occur in real CVs.
            line_y = height - 60
            for piece in name_lines:
                c.drawString(LEFT_MARGIN, line_y, piece)
                line_y -= 22
        else:
            c.drawString(LEFT_MARGIN, height - 60, case.identifiers.name)
        skip_name_row = True
    else:
        c.setFont(FONT_BOLD, 16)
        c.drawString(LEFT_MARGIN, height - 60, render.get("header", "Lebenslauf"))
        skip_name_row = False

    c.setFont(FONT_REGULAR, 12)
    y = height - 110

    for field_name in ROW_ORDER:
        if skip_name_row and field_name == "name":
            continue
        value = getattr(case.identifiers, field_name)
        if value is None:
            continue
        c.drawString(LEFT_MARGIN, y, value)
        y -= LINE_HEIGHT

    _draw_sections(c, sections, LEFT_MARGIN, y)


# ---------------------------------------------------------------------------
# Layout: two-column (Group C subset)
# ---------------------------------------------------------------------------


def _draw_two_column(c, case: Case) -> None:  # noqa: ANN001
    """Left column = contact block (name + identifier values, no labels).
    Right column = Berufserfahrung / Ausbildung / Fähigkeiten sections.

    pdfplumber's ``layout=True`` extraction interleaves text from both
    columns based on y-coordinate; the resulting plain text is fragmented,
    which is exactly the noisy LLM input we want to evaluate against.
    """

    from reportlab.lib.pagesizes import A4

    _, height = A4
    render = case.render
    sections = render.get("sections", DEFAULT_SECTIONS)
    name_uppercase = render.get("name_uppercase", False)
    right_section_x = render.get("right_column_x", 270)

    # --- Left column: contact block --------------------------------------
    left_y = height - 60
    name = case.identifiers.name or ""
    rendered_name = name.upper() if name_uppercase and name else name
    if rendered_name:
        c.setFont(FONT_BOLD, 16)
        c.drawString(LEFT_MARGIN, left_y, rendered_name)
        left_y -= 36

    # Use a slightly smaller font in the contact column so longer addresses
    # still fit on a single visual line. Soft-wrapping the address would
    # break the validation gate: pdfplumber interleaves the two columns by
    # y-coordinate, and content from the right-column section would land
    # between the two halves of a wrapped address — the ground-truth
    # substring would no longer be contiguous in the extracted text.
    c.setFont(FONT_REGULAR, 10)
    for field_name in ROW_ORDER:
        if field_name == "name":
            continue
        value = getattr(case.identifiers, field_name)
        if value is None:
            continue
        c.drawString(LEFT_MARGIN, left_y, value)
        left_y -= LINE_HEIGHT - 4

    # --- Right column: section content -----------------------------------
    right_y = height - 60
    _draw_sections(c, sections, right_section_x, right_y)


# ---------------------------------------------------------------------------
# Layout: pii-header / pii-footer / pii-header-footer (Group C subsets)
# ---------------------------------------------------------------------------


def _draw_pii_header(c, case: Case) -> None:  # noqa: ANN001
    """All identifiers in a header band; sections fill the body below."""

    from reportlab.lib.pagesizes import A4

    _, height = A4
    render = case.render
    sections = render.get("sections", DEFAULT_SECTIONS)

    y = height - 60
    if case.identifiers.name:
        c.setFont(FONT_BOLD, 18)
        c.drawString(LEFT_MARGIN, y, case.identifiers.name)
        y -= 26

    c.setFont(FONT_REGULAR, 10)
    pieces: list[str] = []
    for field_name in ROW_ORDER:
        if field_name == "name":
            continue
        value = getattr(case.identifiers, field_name)
        if value is not None:
            pieces.append(value)
    if pieces:
        c.drawString(LEFT_MARGIN, y, " · ".join(pieces))
        y -= 14

    # Horizontal rule separating header band from body
    c.setLineWidth(0.5)
    c.line(LEFT_MARGIN, y - 6, A4[0] - RIGHT_MARGIN, y - 6)
    y -= 24

    _draw_sections(c, sections, LEFT_MARGIN, y)


def _draw_pii_footer(c, case: Case) -> None:  # noqa: ANN001
    """Sections fill the body; identifiers go in a footer band at the bottom."""

    from reportlab.lib.pagesizes import A4

    width, height = A4
    render = case.render
    sections = render.get("sections", DEFAULT_SECTIONS)

    # Body
    c.setFont(FONT_BOLD, 16)
    c.drawString(LEFT_MARGIN, height - 60, render.get("header", "Lebenslauf"))
    y = height - 100
    _draw_sections(c, sections, LEFT_MARGIN, y)

    # Footer band
    footer_y = 90
    c.setLineWidth(0.5)
    c.line(LEFT_MARGIN, footer_y + 18, width - RIGHT_MARGIN, footer_y + 18)

    c.setFont(FONT_BOLD, 11)
    if case.identifiers.name:
        c.drawString(LEFT_MARGIN, footer_y, case.identifiers.name)
    c.setFont(FONT_REGULAR, 10)
    pieces: list[str] = []
    for field_name in ROW_ORDER:
        if field_name == "name":
            continue
        value = getattr(case.identifiers, field_name)
        if value is not None:
            pieces.append(value)
    if pieces:
        c.drawString(LEFT_MARGIN, footer_y - 14, " · ".join(pieces))


def _draw_pii_header_and_footer(c, case: Case) -> None:  # noqa: ANN001
    """Name + DOB in the header band, contact details in the footer band."""

    from reportlab.lib.pagesizes import A4

    width, height = A4
    render = case.render
    sections = render.get("sections", DEFAULT_SECTIONS)

    # Header band: name (large) + DOB (small) on a second line
    y = height - 60
    if case.identifiers.name:
        c.setFont(FONT_BOLD, 18)
        c.drawString(LEFT_MARGIN, y, case.identifiers.name)
        y -= 22
    if case.identifiers.dob:
        c.setFont(FONT_REGULAR, 11)
        c.drawString(LEFT_MARGIN, y, case.identifiers.dob)
        y -= 18
    c.setLineWidth(0.5)
    c.line(LEFT_MARGIN, y - 6, width - RIGHT_MARGIN, y - 6)
    y -= 22

    _draw_sections(c, sections, LEFT_MARGIN, y)

    # Footer band: address + email + phone
    footer_y = 90
    c.setLineWidth(0.5)
    c.line(LEFT_MARGIN, footer_y + 18, width - RIGHT_MARGIN, footer_y + 18)
    c.setFont(FONT_REGULAR, 10)
    pieces: list[str] = []
    for field_name in ("address", "email", "phone"):
        value = getattr(case.identifiers, field_name)
        if value is not None:
            pieces.append(value)
    if pieces:
        c.drawString(LEFT_MARGIN, footer_y, " · ".join(pieces))


# ---------------------------------------------------------------------------
# Layout: academic-multipage (Group C — real-Austrian-CV style)
# ---------------------------------------------------------------------------


# Address can be a single string (rendered as one line) or a list of strings
# (rendered as consecutive lines — produces a literal "\n" between lines in
# the pdfplumber-extracted text, which the ground-truth value should also
# contain to round-trip cleanly).
def _address_lines(value: str | None, render: dict) -> list[str]:
    """Split ``Identifiers.address`` into one or more visual lines.

    Two sources of multi-line addresses:

    * ``case.identifiers.address`` is a string with literal ``\\n`` — split on
      that. Used by ``academic-multipage`` so the ground truth carries the
      exact newline-bearing form.
    * ``case.render["address_lines"]`` overrides the split (rarely needed —
      only when the GT must stay single-line but the rendered form is
      multi-line, which never happens in practice).
    """

    override = render.get("address_lines")
    if override:
        return list(override)
    if value is None:
        return []
    return value.split("\n")


def _draw_academic_footer(
    c,  # noqa: ANN001
    case: Case,
    *,
    width: float,
    page_num: int,
    total_pages: int,
) -> None:
    """Footer band repeating Name; Phone; Email; Seite N.

    The footer is the whole point of this layout — every page carries a
    one-line PII summary, exactly as the real Wissenschaftlicher and
    Anna-Musterfrau templates do. The locator's all-occurrences fix
    ensures each footer copy is spliced too.
    """

    footer_y = 50
    c.setLineWidth(0.5)
    c.line(LEFT_MARGIN, footer_y + 14, width - RIGHT_MARGIN, footer_y + 14)
    c.setFont(FONT_REGULAR, 9)

    name = case.identifiers.name or ""
    phone = case.identifiers.phone or ""
    email = case.identifiers.email or ""
    pieces = [p for p in (name, phone, email) if p]
    text = "; ".join(pieces)
    if total_pages > 1:
        text = f"{text}    Seite {page_num}/{total_pages}"
    c.drawString(LEFT_MARGIN, footer_y, text)


def _dry_run_pages(case: Case) -> int:
    """Count how many pages ``_draw_academic_multipage`` would emit by
    walking the same flat-items model with no canvas. Used so the
    footer can carry the correct ``Seite N/Total`` text on the real
    render pass.
    """

    from reportlab.lib.pagesizes import A4

    _, height = A4
    body_bottom = 100
    line_height = LINE_HEIGHT
    render = case.render
    sections = render.get("sections", DEFAULT_SECTIONS)

    items: list[tuple[float, float]] = []  # (gap, advance) per drawn line

    items.append((0, line_height))  # Persönliche Daten header
    if case.identifiers.dob is not None:
        items.append((0, line_height))
    items.extend((0, line_height) for _ in _address_lines(case.identifiers.address, render))
    if case.identifiers.phone is not None:
        items.append((0, line_height))
    if case.identifiers.email is not None:
        items.append((0, line_height))
    for section in sections:
        items.append((10, line_height))  # section header (with gap)
        items.extend((0, line_height) for _ in section["lines"])

    def page_start_y(page_index: int) -> float:
        return (height - 100) if page_index == 1 else (height - 80)

    page = 1
    y = page_start_y(page)
    for gap, advance in items:
        if y - gap - advance < body_bottom:
            page += 1
            y = page_start_y(page)
        y -= gap + advance
    return page


def _draw_academic_multipage(c, case: Case) -> None:  # noqa: ANN001
    """Real-Austrian-CV style. Heading with academic title → Persönliche
    Daten block (DOB, multi-line address, phone, email) → main sections.
    Each page carries a footer band repeating ``Name; Phone; Email;
    Seite N/Total``.

    Pagination strategy: walk a flat list of "draw items" — text lines
    paired with a font setup. Each item knows its own line height. When
    an item won't fit above ``body_bottom`` we drop a footer, call
    ``c.showPage()``, restart from the top of the next page, and retry
    the item. A ``page_break_after_section`` flag forces a break between
    Persönliche Daten and the first section so the body opens cleanly.
    Total page count is decided by a dry-run pass beforehand so the
    footer can carry the real ``Seite N/Total`` on every page.
    """

    from reportlab.lib.pagesizes import A4

    width, height = A4
    render = case.render
    sections = render.get("sections", DEFAULT_SECTIONS)
    body_bottom = 100
    line_height = LINE_HEIGHT
    total_pages = max(1, _dry_run_pages(case))

    def start_page(page_index: int) -> float:
        if page_index == 1:
            name = case.identifiers.name or render.get("header", "Lebenslauf")
            c.setFont(FONT_BOLD, 16)
            c.drawString(LEFT_MARGIN, height - 60, name)
            return height - 100
        c.setFont(FONT_REGULAR, 10)
        c.drawString(LEFT_MARGIN, height - 50, "(Fortsetzung)")
        return height - 80

    def end_page(page_index: int) -> None:
        _draw_academic_footer(
            c, case, width=width, page_num=page_index, total_pages=total_pages
        )

    # Build a flat sequence of (font_name, font_size, text, advance, gap)
    # draw items. ``advance`` is how much y to subtract after drawing;
    # ``gap`` is extra y to subtract *before* drawing (used to space
    # section headers from the preceding block).
    items: list[tuple[str, int, str, float, float]] = []

    items.append((FONT_BOLD, 13, "Persönliche Daten", line_height, 0))
    if case.identifiers.dob is not None:
        items.append((FONT_REGULAR, 11, f"Geb.: {case.identifiers.dob}", line_height, 0))
    for line in _address_lines(case.identifiers.address, render):
        items.append((FONT_REGULAR, 11, line, line_height, 0))
    if case.identifiers.phone is not None:
        items.append((FONT_REGULAR, 11, case.identifiers.phone, line_height, 0))
    if case.identifiers.email is not None:
        items.append((FONT_REGULAR, 11, case.identifiers.email, line_height, 0))
    for section in sections:
        items.append((FONT_BOLD, 13, section["header"], line_height, 10))
        for line in section["lines"]:
            items.append((FONT_REGULAR, 11, line, line_height, 0))

    page = 1
    y = start_page(page)
    for font_name, font_size, text, advance, gap in items:
        # If this item won't fit (gap + advance below body_bottom),
        # paginate first. Items advance by their own line height, so a
        # 22-pt advance at y=110 with body_bottom=100 means we can still
        # draw at y=110 and end at y=88 — but 88 < 100, so we paginate.
        prospective_y = y - gap - advance
        if prospective_y < body_bottom:
            end_page(page)
            c.showPage()
            page += 1
            y = start_page(page)
        y -= gap
        c.setFont(font_name, font_size)
        c.drawString(LEFT_MARGIN, y, text)
        y -= advance
    end_page(page)


# ---------------------------------------------------------------------------
# Layout: sidebar (Group C — Lara-Stachelbeere style)
# ---------------------------------------------------------------------------


def _draw_sidebar(c, case: Case) -> None:  # noqa: ANN001
    """Single-page sidebar layout. Full-width title (often comma-suffix
    degree), left rail with section-heading-style contact / Persönliche
    Daten / Sprachen blocks, right column with Berufserfahrung /
    Ausbildung / Fähigkeiten.

    Address is rendered single-line (with ", " separator) so pdfplumber's
    ``layout=True`` interleaving across the two columns doesn't break the
    ground-truth substring check by inserting right-column content
    between the two address lines. The Sprachen list is split on ``, ``
    so each entry renders on its own line — a single multi-language line
    would otherwise overrun the right-column start position.

    ``case.render["with_footer"]`` (default False) draws the same
    ``Name; Phone; Email`` footer band the academic-multipage layout
    uses, for parity with real CVs that mix sidebar layouts with a
    branded page footer.
    """

    from reportlab.lib.pagesizes import A4

    width, height = A4
    render = case.render
    sections = render.get("sections", DEFAULT_SECTIONS)
    languages = render.get("languages", "Deutsch (Muttersprache), Englisch (B2)")
    sidebar_x = LEFT_MARGIN
    main_x = render.get("right_column_x", 240)
    with_footer = render.get("with_footer", False)

    # Full-width title at the top.
    name = case.identifiers.name or render.get("header", "Lebenslauf")
    c.setFont(FONT_BOLD, 16)
    c.drawString(LEFT_MARGIN, height - 60, name)

    # --- Sidebar (left rail) ---------------------------------------------
    left_y = height - 100

    if case.identifiers.email is not None or case.identifiers.phone is not None:
        c.setFont(FONT_BOLD, 12)
        c.drawString(sidebar_x, left_y, "Kontakt")
        left_y -= LINE_HEIGHT
        c.setFont(FONT_REGULAR, 10)
        if case.identifiers.email is not None:
            c.drawString(sidebar_x, left_y, case.identifiers.email)
            left_y -= LINE_HEIGHT - 4
        if case.identifiers.phone is not None:
            c.drawString(sidebar_x, left_y, case.identifiers.phone)
            left_y -= LINE_HEIGHT - 4
        left_y -= 8

    if case.identifiers.dob is not None or case.identifiers.address is not None:
        c.setFont(FONT_BOLD, 12)
        c.drawString(sidebar_x, left_y, "Persönliche Daten")
        left_y -= LINE_HEIGHT
        c.setFont(FONT_REGULAR, 10)
        if case.identifiers.dob is not None:
            c.drawString(sidebar_x, left_y, f"Geb.: {case.identifiers.dob}")
            left_y -= LINE_HEIGHT - 4
        if case.identifiers.address is not None:
            address = case.identifiers.address.replace("\n", ", ")
            c.drawString(sidebar_x, left_y, address)
            left_y -= LINE_HEIGHT - 4
        left_y -= 8

    c.setFont(FONT_BOLD, 12)
    c.drawString(sidebar_x, left_y, "Sprachen")
    left_y -= LINE_HEIGHT
    c.setFont(FONT_REGULAR, 10)
    # Each language entry on its own line — joining them into a single
    # comma-separated string would (a) make the line wider than the
    # sidebar (overlapping into the right column) and (b) read less
    # like a real CV's "Sprachen" block, which always lists languages
    # vertically.
    for entry in [s.strip() for s in languages.split(",") if s.strip()]:
        c.drawString(sidebar_x, left_y, entry)
        left_y -= LINE_HEIGHT - 4

    # --- Main column ------------------------------------------------------
    _draw_sections(c, sections, main_x, height - 100)

    # --- Footer (optional) ------------------------------------------------
    if with_footer:
        _draw_academic_footer(c, case, width=width, page_num=1, total_pages=1)


# ---------------------------------------------------------------------------
# Layout dispatch
# ---------------------------------------------------------------------------

_LAYOUTS = {
    "labeled-one-column": _draw_labeled_one_column,
    "unlabeled-one-column": _draw_unlabeled_one_column,
    "two-column": _draw_two_column,
    "pii-header": _draw_pii_header,
    "pii-footer": _draw_pii_footer,
    "pii-header-footer": _draw_pii_header_and_footer,
    "academic-multipage": _draw_academic_multipage,
    "sidebar": _draw_sidebar,
}


def _draw_case(c, case: Case) -> None:  # noqa: ANN001
    layout = case.render.get("layout", "labeled-one-column")
    try:
        draw_fn = _LAYOUTS[layout]
    except KeyError as exc:
        raise ValueError(
            f"unknown layout {layout!r} for case {case.id} — "
            f"valid layouts: {sorted(_LAYOUTS)}"
        ) from exc
    draw_fn(c, case)


def render_case(case: Case, out_dir: Path) -> Path:
    """Render one case to ``<out_dir>/<case.filename>``."""

    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    _register_fonts()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / case.filename

    c = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    c.setProducer("cv-pseudonymiser eval dataset")
    c.setCreator("cv-pseudonymiser eval dataset")
    c.setTitle(case.id)

    _draw_case(c, case)
    c.showPage()
    c.save()
    return path


def render_all(cases: Sequence[Case], out_dir: Path) -> list[Path]:
    """Render every case in ``cases`` to ``out_dir``. Returns the written paths."""

    return [render_case(case, out_dir) for case in cases]


__all__ = [
    "ASSETS_DIR",
    "DEFAULT_LABELS",
    "DEFAULT_SECTIONS",
    "FONT_BOLD",
    "FONT_REGULAR",
    "ROW_ORDER",
    "render_all",
    "render_case",
]
