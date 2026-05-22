"""OS-keychain wrapper for LLM API keys.

API keys never touch a project file — they live in the OS keychain (macOS
Keychain Services, Windows Credential Locker, Linux Secret Service /
kwallet) keyed by the LLM profile name. Only the presence of a key is
reflected in :attr:`LLMProfile.has_api_key` so the UI can show a
"stored / not stored" badge. Tests use a temporary file backend — see
:func:`use_temp_keyring_for_tests`.
"""

from __future__ import annotations

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

SERVICE = "cv-pseudonymiser"


def set_api_key(profile_name: str, key: str) -> None:
    if not profile_name:
        raise ValueError("profile_name must be non-empty")
    keyring.set_password(SERVICE, profile_name, key)


def get_api_key(profile_name: str) -> str | None:
    try:
        return keyring.get_password(SERVICE, profile_name)
    except KeyringError:
        return None


def delete_api_key(profile_name: str) -> None:
    try:
        keyring.delete_password(SERVICE, profile_name)
    except PasswordDeleteError:
        pass  # idempotent


def has_api_key(profile_name: str) -> bool:
    return get_api_key(profile_name) is not None


def use_temp_keyring_for_tests() -> None:
    """Swap the active keyring for a disposable in-memory one. Tests only."""

    import keyring.backend

    class _MemoryKeyring(keyring.backend.KeyringBackend):
        priority = 1  # type: ignore[assignment]

        def __init__(self) -> None:
            self._store: dict[tuple[str, str], str] = {}

        def get_password(self, service: str, username: str) -> str | None:
            return self._store.get((service, username))

        def set_password(self, service: str, username: str, password: str) -> None:
            self._store[(service, username)] = password

        def delete_password(self, service: str, username: str) -> None:
            self._store.pop((service, username), None)

    keyring.set_keyring(_MemoryKeyring())
