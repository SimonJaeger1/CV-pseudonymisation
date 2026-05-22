"""Campaign — one pseudonymisation batch, typically one job posting."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class CampaignStatus(str, Enum):
    DRAFT = "draft"
    PSEUDONYMISED = "pseudonymised"
    REIDENTIFIED = "re-identified"


class CampaignCreate(BaseModel):
    id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9._-]+$",
        description="Stable identifier; used as the encrypted-DB filename.",
    )
    name: str = Field(min_length=1, max_length=200)


class Campaign(BaseModel):
    id: str
    name: str
    status: CampaignStatus = CampaignStatus.DRAFT
    created_at: datetime
    applicant_count: int = 0
