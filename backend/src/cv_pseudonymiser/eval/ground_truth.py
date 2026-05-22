"""Ground-truth manifest for the 30-CV synthetic evaluation dataset.

Pure stdlib — no reportlab, no pdfplumber — so the eval harness can load the
manifest without the dev extras installed.

Schema (``schema_version: 1``):

.. code-block:: json

    {
      "schema_version": 1,
      "generated_at": "2026-04-28",
      "groups": {
        "A": {"description": "...", "count": 10},
        "B": {"description": "...", "count": 10},
        "C": {"description": "...", "count": 10}
      },
      "cases": [
        {
          "id": "A01",
          "filename": "A01.pdf",
          "quality_group": "A",
          "notes": "complete, all five identifiers present, standard labels",
          "identifiers": {
            "name": "Anna Müller",
            "dob": "12.03.1991",
            "address": "Wiener Strasse 5, 1020 Wien",
            "email": "anna.mueller@example.at",
            "phone": "+43 660 1234567"
          }
        }
      ]
    }

Missing identifiers are encoded as JSON ``null`` (Group B). The identifier
value is the rendered form — for Group C this includes German word-form
dates, ISO dates, and unusual phone formats — because the evaluation is
entity-level exact match.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

SCHEMA_VERSION = 1

#: All identifier categories the prototype detects. Order is the canonical
#: order used in the manifest's ``identifiers`` object.
IDENTIFIER_FIELDS: tuple[str, ...] = ("name", "dob", "address", "email", "phone")

#: Stable group descriptions surfaced both in the manifest and in the thesis
#: chapter 2.4 / 3.4 narrative. Keep in sync with paragraph [126].
GROUP_DESCRIPTIONS: dict[str, str] = {
    "A": "Cleanly formatted, all five direct identifiers present",
    "B": "Mixed difficulty: incomplete identifiers (missing fields, partial values) and synthetic unusual formatting",
    "C": "Real-world Austrian-CV style: academic titles, multi-page with PII footer, sidebar layouts",
}


@dataclass(frozen=True)
class Identifiers:
    """The five direct-identifier values for a single CV.

    Each field holds the *rendered* string — exactly what the LLM is expected
    to extract from the PDF. ``None`` means the identifier is intentionally
    absent from the CV (Group B fully-missing case) and the LLM should not
    detect anything for that category.
    """

    name: str | None
    dob: str | None
    address: str | None
    email: str | None
    phone: str | None

    def as_dict(self) -> dict[str, str | None]:
        return {f: getattr(self, f) for f in IDENTIFIER_FIELDS}

    def items_present(self) -> Iterable[tuple[str, str]]:
        for f in IDENTIFIER_FIELDS:
            v = getattr(self, f)
            if v is not None:
                yield f, v


@dataclass(frozen=True)
class Case:
    """One synthetic CV case in the evaluation set."""

    id: str  # e.g. "A01"
    quality_group: str  # "A" | "B" | "C"
    notes: str
    identifiers: Identifiers
    #: Render-time options (label spelling, address layout, etc.). Kept here
    #: rather than on the renderer call site so the persona definition is
    #: the single source of truth for everything that distinguishes the case.
    render: dict = field(default_factory=dict)

    @property
    def filename(self) -> str:
        return f"{self.id}.pdf"

    def to_manifest_entry(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "quality_group": self.quality_group,
            "notes": self.notes,
            "identifiers": self.identifiers.as_dict(),
        }


def write_manifest(cases: list[Case], path: Path, generated_at: str) -> None:
    """Write the ground-truth JSON manifest atomically (temp file + rename)."""

    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "groups": {
            g: {"description": GROUP_DESCRIPTIONS[g], "count": sum(1 for c in cases if c.quality_group == g)}
            for g in ("A", "B", "C")
        },
        "cases": [c.to_manifest_entry() for c in cases],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def load_ground_truth(path: Path) -> dict:
    """Load and lightly validate the manifest. Used by the eval harness."""

    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported ground-truth schema_version {data.get('schema_version')!r}, "
            f"expected {SCHEMA_VERSION}"
        )
    return data


__all__ = [
    "SCHEMA_VERSION",
    "IDENTIFIER_FIELDS",
    "GROUP_DESCRIPTIONS",
    "Identifiers",
    "Case",
    "write_manifest",
    "load_ground_truth",
    "asdict",  # re-exported for convenience in tests
]
