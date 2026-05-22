"""Identifier-entity types — the five direct identifiers we pseudonymise."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class EntityType(str, Enum):
    """Direct identifier categories."""

    NAME = "NAME"
    DOB = "DOB"
    ADDRESS = "ADDRESS"
    EMAIL = "EMAIL"
    PHONE = "PHONE"


class IdentifierEntity(BaseModel):
    """One identifier span detected in a CV's extracted text."""

    type: EntityType
    text: str = Field(description="The original identifier value as it appeared in the CV.")
    start: int = Field(ge=0, description="Inclusive character offset in the source text.")
    end: int = Field(ge=0, description="Exclusive character offset in the source text.")
