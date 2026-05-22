"""Tolerant-loader regression tests for settings_store.

The settings file may have been written by an earlier version of the
application that included profile names since removed from
``LLMProfileName`` (e.g. the legacy ``"spark"`` preset). ``load_settings``
must drop such entries silently rather than raising at startup.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cv_pseudonymiser.models import LLMProfileName
from cv_pseudonymiser.services import settings_store


@pytest.fixture
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``settings_store`` at a clean per-test directory."""

    monkeypatch.setattr(
        "cv_pseudonymiser.services.settings_store.get_data_dir",
        lambda: tmp_path,
    )
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _write_settings(data_dir: Path, payload: dict) -> None:
    (data_dir / "config" / "settings.json").write_text(json.dumps(payload))


def test_load_settings_drops_unknown_profile_names(isolated_data_dir: Path) -> None:
    """A pre-removal ``"spark"`` entry is silently filtered out."""

    _write_settings(
        isolated_data_dir,
        {
            "active_profile": "local-ollama",
            "profiles": [
                {
                    "name": "local-ollama",
                    "endpoint_url": "http://localhost:11434/v1",
                    "model": "gemma4:e4b",
                    "has_api_key": False,
                },
                {
                    "name": "spark",
                    "endpoint_url": "http://spark.local:8000/v1",
                    "model": "gpt-oss-120b",
                    "has_api_key": False,
                },
            ],
        },
    )

    settings = settings_store.load_settings()
    assert [p.name for p in settings.profiles] == [LLMProfileName.LOCAL_OLLAMA]
    assert settings.active_profile == LLMProfileName.LOCAL_OLLAMA


def test_load_settings_resets_active_profile_when_it_was_removed(
    isolated_data_dir: Path,
) -> None:
    """If the active profile referenced a now-removed name, fall back to a survivor."""

    _write_settings(
        isolated_data_dir,
        {
            "active_profile": "spark",
            "profiles": [
                {
                    "name": "local-ollama",
                    "endpoint_url": "http://localhost:11434/v1",
                    "model": "gemma4:e4b",
                    "has_api_key": False,
                },
                {
                    "name": "spark",
                    "endpoint_url": "http://spark.local:8000/v1",
                    "model": "gpt-oss-120b",
                    "has_api_key": False,
                },
            ],
        },
    )

    settings = settings_store.load_settings()
    assert settings.active_profile == LLMProfileName.LOCAL_OLLAMA
    assert [p.name for p in settings.profiles] == [LLMProfileName.LOCAL_OLLAMA]


def test_load_settings_returns_defaults_when_all_profiles_are_invalid(
    isolated_data_dir: Path,
) -> None:
    """A settings file containing only obsolete profile names regenerates defaults."""

    _write_settings(
        isolated_data_dir,
        {
            "active_profile": "spark",
            "profiles": [
                {
                    "name": "spark",
                    "endpoint_url": "http://spark.local:8000/v1",
                    "model": "gpt-oss-120b",
                    "has_api_key": False,
                },
            ],
        },
    )

    settings = settings_store.load_settings()
    assert settings.active_profile == LLMProfileName.LOCAL_OLLAMA
    assert [p.name for p in settings.profiles] == [LLMProfileName.LOCAL_OLLAMA]
    assert str(settings.profiles[0].endpoint_url) == "http://localhost:11434/v1"


def test_load_settings_returns_defaults_when_file_is_absent(
    isolated_data_dir: Path,
) -> None:
    """First-run path is unaffected by the tolerant-loader changes."""

    settings = settings_store.load_settings()
    assert [p.name for p in settings.profiles] == [LLMProfileName.LOCAL_OLLAMA]
    assert settings.active_profile == LLMProfileName.LOCAL_OLLAMA
