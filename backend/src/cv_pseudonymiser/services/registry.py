"""Encrypted registry of campaign metadata.

Listing campaigns shouldn't open every encrypted DB — one SQLCipher PBKDF2
per file is slow. Instead we keep a tiny AES-GCM-encrypted JSON file at
``<data_dir>/config/registry.enc.json`` whose plaintext holds the bits the
campaigns page needs (id, name, status, created_at, applicant_count). The
key is the same master key SQLCipher uses, so a successful unlock reveals
the registry too. If the registry ever gets lost, the canonical truth
remains the set of files in ``<data_dir>/campaigns/``.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from ..models import CampaignStatus
from .crypto import decrypt_blob, encrypt_blob


class RegistryEntry(BaseModel):
    id: str
    name: str
    status: CampaignStatus = CampaignStatus.DRAFT
    created_at: datetime
    applicant_count: int = 0


class Registry:
    """Atomic, encrypted-on-disk list of campaign metadata."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = Path(data_dir)
        self._path = self._data_dir / "config" / "registry.enc.json"
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def load(self, master_key: bytes) -> list[RegistryEntry]:
        with self._lock:
            return self._load_unlocked(master_key)

    def _load_unlocked(self, master_key: bytes) -> list[RegistryEntry]:
        if not self._path.is_file():
            return []
        plaintext = decrypt_blob(self._path.read_bytes(), master_key)
        data = json.loads(plaintext.decode("utf-8"))
        if not isinstance(data, list):
            raise ValueError("registry payload must be a JSON list")
        return [RegistryEntry.model_validate(item) for item in data]

    def _save_unlocked(self, entries: list[RegistryEntry], master_key: bytes) -> None:
        payload = json.dumps(
            [json.loads(e.model_dump_json()) for e in entries],
            indent=2,
        ).encode("utf-8")
        blob = encrypt_blob(payload, master_key)

        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_bytes(blob)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self._path)

    # -- mutating helpers --------------------------------------------------

    def add(self, entry: RegistryEntry, master_key: bytes) -> None:
        with self._lock:
            entries = self._load_unlocked(master_key)
            if any(e.id == entry.id for e in entries):
                raise KeyError(f"campaign '{entry.id}' already in registry")
            entries.append(entry)
            self._save_unlocked(entries, master_key)

    def update(self, campaign_id: str, master_key: bytes, **patch: object) -> RegistryEntry:
        with self._lock:
            entries = self._load_unlocked(master_key)
            for i, e in enumerate(entries):
                if e.id == campaign_id:
                    updated = e.model_copy(update=patch)
                    entries[i] = updated
                    self._save_unlocked(entries, master_key)
                    return updated
            raise KeyError(f"campaign '{campaign_id}' not found in registry")

    def remove(self, campaign_id: str, master_key: bytes) -> None:
        with self._lock:
            entries = self._load_unlocked(master_key)
            new_entries = [e for e in entries if e.id != campaign_id]
            if len(new_entries) == len(entries):
                return  # idempotent
            self._save_unlocked(new_entries, master_key)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)
