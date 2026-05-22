"""Crypto, mapping_db, and registry — proving NF-01 / NF-02 hold in practice."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cv_pseudonymiser.models import EntityType
from cv_pseudonymiser.models.applicant import Applicant, IdentifierMapping
from cv_pseudonymiser.services.crypto import (
    KdfParams,
    MasterAuth,
    WrongPassword,
    decrypt_blob,
    encrypt_blob,
)
from cv_pseudonymiser.services.mapping_db import CampaignDB, CampaignDBError
from cv_pseudonymiser.services.registry import Registry, RegistryEntry, now_utc

# Speed Argon2id down for tests — full prod params take ~250 ms each, which
# multiplied across the suite would take ages. Production parameters live in
# crypto.KdfParams's defaults.
FAST_KDF = KdfParams(time_cost=1, memory_cost_kib=8 * 1024, parallelism=1)


# -- crypto -----------------------------------------------------------------


def test_aes_gcm_roundtrip() -> None:
    key = b"\x01" * 32
    blob = encrypt_blob(b"secret payload", key)
    assert b"secret payload" not in blob  # ciphertext should not contain plaintext
    assert decrypt_blob(blob, key) == b"secret payload"


def test_aes_gcm_wrong_key_rejected() -> None:
    blob = encrypt_blob(b"payload", b"\x01" * 32)
    with pytest.raises(Exception):
        decrypt_blob(blob, b"\x02" * 32)


def test_master_auth_initialise_then_verify(tmp_path: Path) -> None:
    auth = MasterAuth(tmp_path, kdf=FAST_KDF)
    assert not auth.is_initialised()

    key1 = auth.initialise("hunter2")
    assert auth.is_initialised()
    assert (tmp_path / "config" / "master.json").exists()

    key2 = auth.verify("hunter2")
    assert key1 == key2
    assert len(key1) == 32


def test_master_auth_rejects_wrong_password(tmp_path: Path) -> None:
    auth = MasterAuth(tmp_path, kdf=FAST_KDF)
    auth.initialise("right")
    with pytest.raises(WrongPassword):
        auth.verify("wrong")


def test_master_auth_refuses_to_overwrite(tmp_path: Path) -> None:
    auth = MasterAuth(tmp_path, kdf=FAST_KDF)
    auth.initialise("first")
    with pytest.raises(FileExistsError):
        auth.initialise("second")


# -- mapping_db -------------------------------------------------------------


def _example_applicant(pseudonym_id: int = 1) -> Applicant:
    return Applicant(
        pseudonym_id=pseudonym_id,
        source_filename="anna.pdf",
        pseudonymised_text=f"Name: [NAME_{pseudonym_id}]",
        identifiers=[
            IdentifierMapping(
                type=EntityType.NAME,
                slot=f"[NAME_{pseudonym_id}]",
                value="Anna Schmidt",
            ),
        ],
    )


def test_mapping_db_roundtrip_with_correct_key(tmp_path: Path) -> None:
    key = b"\xab" * 32
    db = CampaignDB(tmp_path / "test.enc.db")
    db.create(key, name="Senior", status="draft")

    db.add_applicant(key, _example_applicant(1))
    applicants = db.list_applicants(key)
    assert [a.pseudonym_id for a in applicants] == [1]
    assert applicants[0].identifiers[0].value == "Anna Schmidt"
    assert db.applicant_count(key) == 1
    assert db.next_pseudonym_id(key) == 2

    db.set_status(key, "pseudonymised")
    assert db.get_meta(key)["status"] == "pseudonymised"


def test_cloud_response_roundtrip(tmp_path: Path) -> None:
    """The stored cloud-response file must survive a close+reopen cycle and
    must overwrite cleanly when a second file replaces the first."""

    key = b"\xab" * 32
    db_path = tmp_path / "cloud.enc.db"
    db = CampaignDB(db_path)
    db.create(key, name="Senior", status="draft")

    assert db.get_cloud_response(key) is None

    db.set_cloud_response(
        key,
        raw=b'{"applicants":[{"applicant_id":1}]}',
        original_filename="first.json",
        uploaded_at="2026-05-08T10:00:00+00:00",
    )

    # Round-trip via a fresh CampaignDB instance — same key, new connection.
    db_again = CampaignDB(db_path)
    stored = db_again.get_cloud_response(key)
    assert stored is not None
    raw, filename, uploaded_at = stored
    assert raw == b'{"applicants":[{"applicant_id":1}]}'
    assert filename == "first.json"
    assert uploaded_at == "2026-05-08T10:00:00+00:00"

    # Replace overwrites the single row rather than accumulating history.
    db_again.set_cloud_response(
        key,
        raw=b'{"applicants":[{"applicant_id":2}]}',
        original_filename="second.json",
        uploaded_at="2026-05-08T11:00:00+00:00",
    )
    stored = db_again.get_cloud_response(key)
    assert stored is not None
    assert stored[0] == b'{"applicants":[{"applicant_id":2}]}'
    assert stored[1] == "second.json"

    db_again.clear_cloud_response(key)
    assert db_again.get_cloud_response(key) is None


def test_cloud_response_table_added_to_pre_existing_db(tmp_path: Path) -> None:
    """A campaign DB created before the cloud_response table existed must
    still open cleanly — the migration runs on every open() and creates the
    table if missing."""

    import sqlcipher3

    from cv_pseudonymiser.services.mapping_db import _format_key_pragma

    key = b"\xab" * 32
    db_path = tmp_path / "legacy.enc.db"

    # Manually build a "legacy" DB with only the pre-existing tables.
    conn = sqlcipher3.connect(str(db_path))
    try:
        conn.execute(f'PRAGMA key = "{_format_key_pragma(key)}"')
        conn.execute("PRAGMA cipher_page_size = 4096")
        conn.executescript(
            """
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE applicants (pseudonym_id INTEGER PRIMARY KEY,
                source_filename TEXT NOT NULL, pseudonymised_text TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT '2026-01-01');
            CREATE TABLE identifiers (id INTEGER PRIMARY KEY AUTOINCREMENT,
                pseudonym_id INTEGER NOT NULL, type TEXT NOT NULL,
                slot TEXT NOT NULL, value TEXT NOT NULL);
            INSERT INTO meta(key, value) VALUES ('name', 'L'), ('status', 'draft');
            """
        )
        conn.commit()
    finally:
        conn.close()

    db = CampaignDB(db_path)
    assert db.get_cloud_response(key) is None
    db.set_cloud_response(
        key, raw=b"hello", original_filename="x.json", uploaded_at="now"
    )
    assert db.get_cloud_response(key) == (b"hello", "x.json", "now")


def test_mapping_db_wrong_key_is_rejected(tmp_path: Path) -> None:
    right = b"\xab" * 32
    wrong = b"\xcd" * 32
    db = CampaignDB(tmp_path / "test.enc.db")
    db.create(right, name="Senior", status="draft")
    db.add_applicant(right, _example_applicant(1))

    db_wrong = CampaignDB(tmp_path / "test.enc.db")
    with pytest.raises(CampaignDBError):
        db_wrong.list_applicants(wrong)


def test_mapping_db_file_contains_no_plaintext(tmp_path: Path) -> None:
    key = b"\xab" * 32
    db = CampaignDB(tmp_path / "test.enc.db")
    db.create(key, name="Senior Engineer", status="draft")
    db.add_applicant(key, _example_applicant(1))

    raw = (tmp_path / "test.enc.db").read_bytes()
    assert b"Anna Schmidt" not in raw
    assert b"Senior Engineer" not in raw
    assert raw[:6] != b"SQLite", "DB header must not be visible on disk"


# -- registry ---------------------------------------------------------------


def test_registry_roundtrip(tmp_path: Path) -> None:
    key = b"\xef" * 32
    reg = Registry(tmp_path)
    assert reg.load(key) == []

    entry = RegistryEntry(
        id="2026-04-DE-001", name="Senior", created_at=now_utc(), applicant_count=0
    )
    reg.add(entry, key)

    loaded = reg.load(key)
    assert [e.id for e in loaded] == ["2026-04-DE-001"]

    updated = reg.update("2026-04-DE-001", key, applicant_count=3)
    assert updated.applicant_count == 3
    assert reg.load(key)[0].applicant_count == 3

    reg.remove("2026-04-DE-001", key)
    assert reg.load(key) == []


def test_registry_file_is_encrypted(tmp_path: Path) -> None:
    key = b"\xef" * 32
    reg = Registry(tmp_path)
    reg.add(
        RegistryEntry(
            id="job-001", name="Confidential Internal Codename", created_at=now_utc()
        ),
        key,
    )
    raw = (tmp_path / "config" / "registry.enc.json").read_bytes()
    assert b"Confidential Internal Codename" not in raw
    assert b"job-001" not in raw


# -- restart simulation -----------------------------------------------------


def test_data_survives_restart(unlocked_client: TestClient, data_dir, cv_pdfs) -> None:
    """Write data, simulate process restart, re-unlock, expect data intact."""

    c = unlocked_client
    c.post("/api/campaigns", json={"id": "persist-001", "name": "Survives"})
    pdf_bytes = cv_pdfs["A1_anna_schmidt.pdf"].read_bytes()
    c.post(
        "/api/campaigns/persist-001/upload",
        files=[("files", ("A1_anna_schmidt.pdf", pdf_bytes, "application/pdf"))],
    )

    # Simulate restart: drop singletons, build a fresh client.
    from cv_pseudonymiser.services import store as store_module
    from cv_pseudonymiser.services import unlock_state as unlock_module

    store_module.reset_for_tests()
    unlock_module.reset_for_tests()

    from cv_pseudonymiser.main import app

    fresh = TestClient(app)
    state = fresh.get("/api/auth/state").json()
    assert state == {"initialised": True, "locked": True}

    # Hitting a gated endpoint while locked must 401.
    assert fresh.get("/api/campaigns").status_code == 401

    fresh.post("/api/unlock", json={"password": "test-password"})
    campaigns = fresh.get("/api/campaigns").json()
    assert [c["id"] for c in campaigns] == ["persist-001"]
    applicants = fresh.get("/api/campaigns/persist-001/applicants").json()
    assert len(applicants[0]["identifiers"]) == 5
