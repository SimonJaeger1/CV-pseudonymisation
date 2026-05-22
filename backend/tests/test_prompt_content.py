"""Pin the prompt's v2 coverage fixes (2026-05-08).

Three failure modes were observed on real CVs and on Group C of the
evaluation set:

1. The applicant's name presented as the document title or page header
   was wrongly excluded by v1's overly broad "headings" rule.
2. Academic titles/degrees adjacent to the name (Mag., Dr., Prof., BSc.,
   MSc., MA, MBA, Dipl.-Ing.) were dropped from the NAME span.
3. Multi-line addresses (street + house number on one line, postal code
   + city on the next) were either truncated or paraphrased into a
   comma-joined form that the Python locator then dropped as
   hallucination.

These tests don't run an LLM — they assert the prompt **text** still
contains the v2 instructions that target each failure mode. If a future
edit silently reverts the wording, the test fails before any live eval
or thesis re-run picks up regressed numbers.

The matching is intentionally substring-based (case-insensitive where
sensible) rather than full-line equality — readability tweaks to the
prompt should not break the test, only deletions of the targeted
instructions should.
"""

from __future__ import annotations

import re

from cv_pseudonymiser.services.llm_detect import PROMPT_PATH, load_prompt


def test_prompt_loads_and_is_non_trivial() -> None:
    text = load_prompt()
    assert PROMPT_PATH.is_file()
    assert len(text) > 500


def test_prompt_pins_version_three() -> None:
    """The header records the prompt version. Bumping the file without
    bumping the version number — or vice versa — makes thesis chapter
    3.4 ambiguous about which prompt was evaluated. v3 broadened
    academic-title coverage."""

    text = load_prompt()
    assert re.search(r"^# Version: 3\b", text, re.MULTILINE), (
        "expected '# Version: 3' header line"
    )


def test_prompt_covers_name_as_document_title() -> None:
    """v1's rule 3 wrongly read as 'any name positioned as a heading is
    not an identifier'. v2 must explicitly call out that the applicant's
    own name remains a NAME identifier when it is the document title."""

    text = load_prompt().lower()
    assert "document title" in text or "document's title" in text, (
        "expected v2 to clarify that the applicant's name is still NAME "
        "when it is the document title"
    )
    assert "page header" in text, (
        "expected v2 to also cover the page-header case"
    )


def test_prompt_covers_academic_titles_and_degrees() -> None:
    """German CVs commonly carry Mag./Dr./BSc./MSc. adjacent to the
    name. v1 didn't mention them at all and the LLM dropped them as
    'job titles' (rule 4). v2 included a base set; v3 broadens to
    Austrian feminine forms and Latin disciplinary qualifiers after
    observing real CVs.
    """

    text = load_prompt()
    # Base set from v2 — must remain.
    for marker in ("Mag.", "Dr.", "BSc.", "MSc.", "Dipl.-Ing."):
        assert marker in text, f"expected the prompt to enumerate '{marker}'"
    # v3 additions — Austrian feminine forms and Latin disciplinary
    # qualifiers were the categories the real Anna-Musterfrau /
    # Lara-Stachelbeere CVs exposed.
    for marker in ("Dr.in", "Mag.a", "Mag.in", "Univ.-Prof.", "rer. nat.", "PhD"):
        assert marker in text, f"expected the v3 prompt to enumerate '{marker}'"
    # The instruction must say titles/degrees go *with* the name, not as
    # separate entities.
    assert "academic" in text.lower() or "degree" in text.lower()


def test_prompt_covers_multi_line_addresses() -> None:
    """Two-line addresses (street + PLZ on separate lines) failed under
    v1: the LLM either truncated to the first line or comma-joined the
    two lines, which the substring-based locator then dropped."""

    text = load_prompt().lower()
    assert "two lines" in text or "multiple lines" in text, (
        "expected v2 to mention that addresses can span two/multiple lines"
    )
    # The 'keep the literal newline' instruction is what makes the
    # locator hit. If this gets stripped, addresses regress silently.
    assert "newline" in text


def test_prompt_includes_a_multiline_address_example() -> None:
    """The few-shot example carries far more weight than the prose. v2
    must include at least one example whose ADDRESS value contains a
    literal '\\n' — anything else and the LLM has nothing to imitate."""

    text = load_prompt()
    # The literal two characters \ and n inside a JSON string in the
    # example output (e.g. "Wiener Straße 5\n1020 Wien").
    assert r'\n' in text, (
        "expected the second example to demonstrate a multi-line ADDRESS "
        "by putting a literal \\n inside the JSON string"
    )
