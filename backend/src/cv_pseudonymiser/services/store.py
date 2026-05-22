"""Persistent CampaignStore — encrypted SQLite per campaign + encrypted registry.

Route handlers see the same ``create`` / ``list`` / ``get`` /
``add_applicant`` surface regardless of how persistence works underneath.

A single :class:`threading.Lock` serialises mutating operations across the
whole store. The prototype is single-user single-process; scaling beyond
that would mean dropping this lock and relying on SQLCipher's per-DB
row-level locking instead.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Callable
from pathlib import Path

from ..models import Campaign, CampaignStatus, EntityType
from ..models.applicant import Applicant
from .mapping_db import CampaignDB
from .registry import Registry, RegistryEntry, now_utc
from .unlock_state import UnlockState, get_unlock_state


class CampaignNotFound(KeyError):
    pass


class CampaignAlreadyExists(KeyError):
    pass


_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


def _campaign_db_path(data_dir: Path, campaign_id: str) -> Path:
    if not _ID_PATTERN.fullmatch(campaign_id):
        raise ValueError(f"invalid campaign id: {campaign_id!r}")
    return data_dir / "campaigns" / f"{campaign_id}.enc.db"


class CampaignStore:
    def __init__(self, data_dir: Path, unlock: UnlockState | None = None) -> None:
        self._data_dir = Path(data_dir)
        self._registry = Registry(self._data_dir)
        self._unlock = unlock or get_unlock_state()
        self._lock = threading.Lock()

    # -- helpers -----------------------------------------------------------

    def _key(self) -> bytes:
        return self._unlock.require()

    def _db(self, campaign_id: str) -> CampaignDB:
        return CampaignDB(_campaign_db_path(self._data_dir, campaign_id))

    def _entry_to_campaign(self, e: RegistryEntry) -> Campaign:
        return Campaign(
            id=e.id,
            name=e.name,
            status=e.status,
            created_at=e.created_at,
            applicant_count=e.applicant_count,
        )

    # -- campaigns ---------------------------------------------------------

    def create(self, campaign_id: str, name: str) -> Campaign:
        with self._lock:
            key = self._key()
            db = self._db(campaign_id)
            if db.exists:
                raise CampaignAlreadyExists(campaign_id)
            existing = {e.id for e in self._registry.load(key)}
            if campaign_id in existing:
                raise CampaignAlreadyExists(campaign_id)

            db.create(key, name=name, status=CampaignStatus.DRAFT.value)
            entry = RegistryEntry(
                id=campaign_id,
                name=name,
                status=CampaignStatus.DRAFT,
                created_at=now_utc(),
                applicant_count=0,
            )
            self._registry.add(entry, key)
            return self._entry_to_campaign(entry)

    def list(self) -> list[Campaign]:
        key = self._key()
        entries = self._registry.load(key)
        entries.sort(key=lambda e: e.created_at, reverse=True)
        return [self._entry_to_campaign(e) for e in entries]

    def get(self, campaign_id: str) -> Campaign:
        key = self._key()
        for e in self._registry.load(key):
            if e.id == campaign_id:
                return self._entry_to_campaign(e)
        raise CampaignNotFound(campaign_id)

    def delete(self, campaign_id: str) -> None:
        with self._lock:
            key = self._key()
            # Unlink the encrypted DB first so we never end up with a registry
            # entry pointing at a still-existing file. If the unlink fails the
            # registry still references the DB and a retry can complete the
            # deletion.
            self._db(campaign_id).delete_file()
            self._registry.remove(campaign_id, key)

    def mark_status(self, campaign_id: str, status: CampaignStatus) -> Campaign:
        with self._lock:
            key = self._key()
            db = self._db(campaign_id)
            if not db.exists:
                raise CampaignNotFound(campaign_id)
            db.set_status(key, status.value)
            updated = self._registry.update(campaign_id, key, status=status)
            return self._entry_to_campaign(updated)

    # -- applicants --------------------------------------------------------

    def add_applicant(self, campaign_id: str, applicant: Applicant) -> Campaign:
        with self._lock:
            key = self._key()
            db = self._db(campaign_id)
            if not db.exists:
                raise CampaignNotFound(campaign_id)
            db.add_applicant(key, applicant)
            count = db.applicant_count(key)
            updated = self._registry.update(campaign_id, key, applicant_count=count)
            return self._entry_to_campaign(updated)

    def add_applicant_atomic(
        self,
        campaign_id: str,
        factory: Callable[[int], Applicant],
    ) -> Applicant:
        """Allocate the next pseudonym_id and persist the applicant atomically.

        ``factory`` is called inside the store lock with the freshly allocated
        ID and must return a fully built :class:`Applicant`. Holding the lock
        across ``factory`` (which typically runs the LLM detector) serialises
        concurrent uploads to the same campaign — acceptable for a single-user
        prototype, and the only way to keep ``next_pseudonym_id`` race-free
        without UPSERT-style retry on the slot text.
        """

        with self._lock:
            key = self._key()
            db = self._db(campaign_id)
            if not db.exists:
                raise CampaignNotFound(campaign_id)
            next_id = db.next_pseudonym_id(key)
            applicant = factory(next_id)
            db.add_applicant(key, applicant)
            count = db.applicant_count(key)
            self._registry.update(campaign_id, key, applicant_count=count)
            return applicant

    def list_applicants(self, campaign_id: str) -> list[Applicant]:
        key = self._key()
        db = self._db(campaign_id)
        if not db.exists:
            raise CampaignNotFound(campaign_id)
        return db.list_applicants(key)

    def next_pseudonym_id(self, campaign_id: str) -> int:
        key = self._key()
        db = self._db(campaign_id)
        if not db.exists:
            raise CampaignNotFound(campaign_id)
        return db.next_pseudonym_id(key)

    def add_manual_identifier(
        self,
        campaign_id: str,
        *,
        pseudonym_id: int,
        entity_type: EntityType,
        start: int,
        end: int,
    ) -> Applicant:
        with self._lock:
            key = self._key()
            db = self._db(campaign_id)
            if not db.exists:
                raise CampaignNotFound(campaign_id)
            return db.add_manual_identifier(
                key,
                pseudonym_id=pseudonym_id,
                entity_type=entity_type,
                start=start,
                end=end,
            )

    def delete_manual_identifier(
        self,
        campaign_id: str,
        *,
        pseudonym_id: int,
        identifier_id: int,
    ) -> Applicant:
        with self._lock:
            key = self._key()
            db = self._db(campaign_id)
            if not db.exists:
                raise CampaignNotFound(campaign_id)
            return db.delete_manual_identifier(
                key,
                pseudonym_id=pseudonym_id,
                identifier_id=identifier_id,
            )

    # -- cloud-response persistence ---------------------------------------

    def set_cloud_response(
        self,
        campaign_id: str,
        *,
        raw: bytes,
        original_filename: str,
        uploaded_at: str,
    ) -> None:
        with self._lock:
            key = self._key()
            db = self._db(campaign_id)
            if not db.exists:
                raise CampaignNotFound(campaign_id)
            db.set_cloud_response(
                key,
                raw=raw,
                original_filename=original_filename,
                uploaded_at=uploaded_at,
            )

    def get_cloud_response(
        self, campaign_id: str
    ) -> tuple[bytes, str, str] | None:
        key = self._key()
        db = self._db(campaign_id)
        if not db.exists:
            raise CampaignNotFound(campaign_id)
        return db.get_cloud_response(key)


# -- factory ---------------------------------------------------------------

_store_singleton: CampaignStore | None = None
_store_data_dir: Path | None = None

# Anchor on this file's location so the resolved path is independent of the
# process cwd. Layout: src/cv_pseudonymiser/services/store.py → parents[4] = app/.
_APP_DIR = Path(__file__).resolve().parents[4]


def get_data_dir() -> Path:
    """Resolve the data directory for this process.

    Order of precedence:
      1. ``CV_PSEUDONYM_DATA_DIR`` env var (used by tests for tmpdir isolation).
      2. ``app/data/`` resolved relative to this file.
    """

    override = os.environ.get("CV_PSEUDONYM_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return _APP_DIR / "data"


def get_store() -> CampaignStore:
    global _store_singleton, _store_data_dir
    target = get_data_dir()
    if _store_singleton is None or _store_data_dir != target:
        _store_singleton = CampaignStore(target)
        _store_data_dir = target
    return _store_singleton


def reset_for_tests() -> None:
    """Test-only: forget the cached singleton so tests can swap data_dir."""

    global _store_singleton, _store_data_dir
    _store_singleton = None
    _store_data_dir = None
