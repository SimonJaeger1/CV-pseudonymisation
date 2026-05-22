"""Applicant — one CV processed inside a campaign."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .entity import EntityType


class IdentifierMapping(BaseModel):
    """One row of the lookup table for a given applicant.

    `value` is the original PII; this column only ever lives inside the
    encrypted SQLCipher page and the in-memory request that wrote it.
    """

    type: EntityType
    slot: str = Field(description="Token used in the pseudonymised text, e.g. '[NAME_1]'.")
    value: str
    id: int | None = Field(
        default=None,
        description="DB row id; populated when read from the encrypted store. None for "
        "rows still in transit before the first persist.",
    )
    is_manual: bool = Field(
        default=False,
        description="True if this row was added or extended by the HR user via the "
        "manual-mark workflow; False for rows produced by the LLM detector.",
    )


class Applicant(BaseModel):
    pseudonym_id: int = Field(ge=1, description="Per-campaign sequential applicant ID.")
    source_filename: str
    pseudonymised_text: str
    identifiers: list[IdentifierMapping] = Field(default_factory=list)
