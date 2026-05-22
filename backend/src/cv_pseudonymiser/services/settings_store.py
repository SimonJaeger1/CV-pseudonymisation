"""Disk-backed settings storage for LLM profiles.

Lives outside ``api/`` so other modules (the upload handler's detector
dependency, the test-connection endpoint) can read and write the active
profile without reaching across routers.

API keys are NOT stored here — they live in the OS keychain. This
module only ever sees the metadata flagged ``has_api_key``.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from ..models import LLMProfile, LLMProfileName, Settings
from .store import get_data_dir

_SETTINGS_FILENAME = "settings.json"
_lock = threading.Lock()


def _settings_path() -> Path:
    return get_data_dir() / "config" / _SETTINGS_FILENAME


def _default_settings() -> Settings:
    return Settings(
        active_profile=LLMProfileName.LOCAL_OLLAMA,
        profiles=[
            LLMProfile(
                name=LLMProfileName.LOCAL_OLLAMA,
                endpoint_url="http://localhost:11434/v1",
                model="gemma4:e4b",
                has_api_key=False,
            ),
        ],
    )


def load_settings() -> Settings:
    """Read the persisted settings, falling back to defaults on first run.

    Tolerates settings files written by an earlier version of the
    application that contained profile names since removed from
    :class:`LLMProfileName` (e.g. the legacy ``"spark"`` preset). Such
    profiles are silently dropped; if the
    active profile referenced one of them, the active profile is reset to
    the first surviving profile, and if no profiles survive at all the
    defaults are returned.
    """

    path = _settings_path()
    if not path.is_file():
        return _default_settings()
    raw = json.loads(path.read_text())

    valid_names = {n.value for n in LLMProfileName}
    profiles = raw.get("profiles")
    if isinstance(profiles, list):
        raw["profiles"] = [
            p
            for p in profiles
            if isinstance(p, dict) and p.get("name") in valid_names
        ]

    if not raw.get("profiles"):
        return _default_settings()

    if raw.get("active_profile") not in {p["name"] for p in raw["profiles"]}:
        raw["active_profile"] = raw["profiles"][0]["name"]

    return Settings.model_validate(raw)


def save_settings(settings: Settings) -> None:
    """Atomically replace the on-disk settings file."""

    path = _settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(settings.model_dump_json(indent=2))
    os.replace(tmp, path)


def settings_lock() -> threading.Lock:
    """Shared lock so the settings router serialises read-modify-write cycles."""

    return _lock
