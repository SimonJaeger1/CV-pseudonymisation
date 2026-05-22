"""LLM profile and global settings."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, HttpUrl


class LLMProfileName(str, Enum):
    LOCAL_OLLAMA = "local-ollama"
    CUSTOM = "custom"


class LLMProfile(BaseModel):
    """Configuration for one OpenAI-compatible LLM endpoint."""

    name: LLMProfileName
    endpoint_url: HttpUrl = Field(
        description="Base URL ending in /v1, e.g. http://localhost:11434/v1",
    )
    model: str = Field(min_length=1, description="Model name as the server expects it.")
    has_api_key: bool = Field(
        default=False,
        description="True if an API key is stored for this profile (kept in OS keychain).",
    )


class Settings(BaseModel):
    active_profile: LLMProfileName = LLMProfileName.LOCAL_OLLAMA
    profiles: list[LLMProfile]


class TestConnectionResult(BaseModel):
    ok: bool
    detail: str
    models: list[str] = Field(default_factory=list)
