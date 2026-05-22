"""LLM profile settings — persisted JSON + OS-keychain API keys."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, HttpUrl

from ..models import LLMProfile, LLMProfileName, Settings
from ..models.settings import TestConnectionResult
from ..services import keychain
from ..services.llm_client import LLMClientError, OpenAICompatibleClient
from ..services.settings_store import load_settings, save_settings, settings_lock
from ._deps import require_unlocked

router = APIRouter(
    prefix="/api/settings",
    tags=["settings"],
    dependencies=[Depends(require_unlocked)],
)


def _annotate_keys(settings: Settings) -> Settings:
    """Refresh ``has_api_key`` flags from the live keychain — never returns secrets."""

    return Settings(
        active_profile=settings.active_profile,
        profiles=[
            p.model_copy(update={"has_api_key": keychain.has_api_key(p.name.value)})
            for p in settings.profiles
        ],
    )


@router.get("", response_model=Settings)
def get_settings() -> Settings:
    with settings_lock():
        return _annotate_keys(load_settings())


class SettingsUpdate(BaseModel):
    active_profile: LLMProfileName | None = None
    profiles: list[LLMProfile] | None = None


@router.put("", response_model=Settings)
def update_settings(update: SettingsUpdate) -> Settings:
    with settings_lock():
        current = load_settings()
        new_active = update.active_profile or current.active_profile
        new_profiles = update.profiles if update.profiles is not None else current.profiles
        if not any(p.name == new_active for p in new_profiles):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Active profile '{new_active}' not present in the profile list.",
            )
        next_settings = Settings(active_profile=new_active, profiles=new_profiles)
        save_settings(next_settings)
        return _annotate_keys(next_settings)


class ApiKeyUpdate(BaseModel):
    profile: LLMProfileName
    api_key: str | None  # null/empty => delete the stored key


@router.put("/api-key", response_model=Settings)
def set_api_key(payload: ApiKeyUpdate) -> Settings:
    with settings_lock():
        if payload.api_key:
            keychain.set_api_key(payload.profile.value, payload.api_key)
        else:
            keychain.delete_api_key(payload.profile.value)
        return _annotate_keys(load_settings())


class TestConnectionRequest(BaseModel):
    """Optional override of the saved active profile for this single probe.

    Lets the Settings page test the values currently in the form before the
    operator commits them with Save. Any field left ``None`` falls back to
    the corresponding saved value. With no body at all the endpoint
    behaves as before — testing the saved active profile as-is.
    """

    profile: LLMProfileName | None = None
    endpoint_url: HttpUrl | None = None
    model: str | None = None


@router.post("/test", response_model=TestConnectionResult)
def test_connection(
    payload: TestConnectionRequest | None = None,
) -> TestConnectionResult:
    """Real probe of the (optionally overridden) active profile."""

    with settings_lock():
        settings = load_settings()
    saved_active = next(
        (p for p in settings.profiles if p.name == settings.active_profile),
        None,
    )

    profile_name = (
        (payload.profile if payload else None) or settings.active_profile
    )
    endpoint_url = (
        (payload.endpoint_url if payload else None)
        or (saved_active.endpoint_url if saved_active else None)
    )
    model = (
        (payload.model if payload else None)
        or (saved_active.model if saved_active else None)
    )

    if endpoint_url is None or model is None:
        return TestConnectionResult(ok=False, detail="No active profile configured.")

    client = OpenAICompatibleClient(
        base_url=str(endpoint_url),
        model=model,
        api_key=keychain.get_api_key(profile_name.value),
        timeout=10.0,
    )
    try:
        models = client.list_models()
    except LLMClientError as exc:
        return TestConnectionResult(
            ok=False,
            detail=f"Could not reach {endpoint_url}: {exc}",
        )

    detail = f"Reached {endpoint_url}; model '{model}' "
    detail += "is available." if model in models else (
        f"is NOT in the server's model list. Available: {', '.join(models[:8])}"
        + ("…" if len(models) > 8 else "")
    )
    return TestConnectionResult(ok=model in models, detail=detail, models=models)
