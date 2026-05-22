"""Master-password authentication and at-rest encryption helpers.

Argon2id derives a 32-byte master key from the password; AES-256-GCM
encrypts small blobs (the encrypted registry). The on-disk verifier file at
``<data_dir>/config/master.json`` lets us check a password without opening
any campaign DB.

The SQLCipher pragma for campaign DBs lives in ``mapping_db.py`` — it takes
the master key as a raw key and adds its own per-DB PBKDF2 with a header
salt. The in-memory copy of the master key lives in ``unlock_state.py``.
"""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from argon2.low_level import Type, hash_secret_raw
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# 32 bytes => AES-256.
KEY_BYTES = 32
SALT_BYTES = 16
NONCE_BYTES = 12

# Verifier plaintext is a fixed magic string. Decrypting it successfully with a
# candidate key proves the password is correct (AES-GCM authenticates).
_VERIFIER_PLAINTEXT = b"CV-PSEUDONYM-V1"


@dataclass(frozen=True)
class KdfParams:
    """Argon2id parameters chosen for the master-password unlock."""

    time_cost: int = 3
    memory_cost_kib: int = 64 * 1024  # 64 MiB
    parallelism: int = 4

    def derive(self, password: str, salt: bytes) -> bytes:
        if not password:
            raise ValueError("password must not be empty")
        if len(salt) != SALT_BYTES:
            raise ValueError(f"salt must be {SALT_BYTES} bytes, got {len(salt)}")
        return hash_secret_raw(
            secret=password.encode("utf-8"),
            salt=salt,
            time_cost=self.time_cost,
            memory_cost=self.memory_cost_kib,
            parallelism=self.parallelism,
            hash_len=KEY_BYTES,
            type=Type.ID,
        )


def encrypt_blob(plaintext: bytes, key: bytes) -> bytes:
    """AES-256-GCM encrypt with a random 12-byte nonce. Layout: nonce || ct."""

    if len(key) != KEY_BYTES:
        raise ValueError(f"key must be {KEY_BYTES} bytes")
    nonce = os.urandom(NONCE_BYTES)
    ct = AESGCM(key).encrypt(nonce, plaintext, associated_data=None)
    return nonce + ct


def decrypt_blob(blob: bytes, key: bytes) -> bytes:
    """Inverse of :func:`encrypt_blob`. Raises if key or ciphertext is wrong."""

    if len(key) != KEY_BYTES:
        raise ValueError(f"key must be {KEY_BYTES} bytes")
    if len(blob) < NONCE_BYTES + 16:  # tag is 16 bytes
        raise ValueError("ciphertext too short")
    nonce, ct = blob[:NONCE_BYTES], blob[NONCE_BYTES:]
    return AESGCM(key).decrypt(nonce, ct, associated_data=None)


# --- Master verifier file -------------------------------------------------


class WrongPassword(Exception):
    """Raised when a unlock attempt fails the verifier check."""


@dataclass
class MasterFile:
    """On-disk representation of ``data/config/master.json``."""

    salt: bytes
    verifier_blob: bytes  # AES-GCM encryption of _VERIFIER_PLAINTEXT under master key
    kdf: KdfParams

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": 1,
                "kdf": {
                    "algorithm": "argon2id",
                    "time_cost": self.kdf.time_cost,
                    "memory_cost_kib": self.kdf.memory_cost_kib,
                    "parallelism": self.kdf.parallelism,
                },
                "salt_hex": self.salt.hex(),
                "verifier_hex": self.verifier_blob.hex(),
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, raw: str) -> "MasterFile":
        data = json.loads(raw)
        if data.get("version") != 1:
            raise ValueError(f"unsupported master.json version: {data.get('version')!r}")
        if data.get("kdf", {}).get("algorithm") != "argon2id":
            raise ValueError("unsupported KDF algorithm — only argon2id is supported")
        return cls(
            salt=bytes.fromhex(data["salt_hex"]),
            verifier_blob=bytes.fromhex(data["verifier_hex"]),
            kdf=KdfParams(
                time_cost=int(data["kdf"]["time_cost"]),
                memory_cost_kib=int(data["kdf"]["memory_cost_kib"]),
                parallelism=int(data["kdf"]["parallelism"]),
            ),
        )


class MasterAuth:
    """Read/write ``<data_dir>/config/master.json`` and verify passwords."""

    def __init__(self, data_dir: Path, kdf: KdfParams | None = None) -> None:
        self._data_dir = Path(data_dir)
        self._path = self._data_dir / "config" / "master.json"
        self._kdf = kdf or KdfParams()

    @property
    def path(self) -> Path:
        return self._path

    def is_initialised(self) -> bool:
        return self._path.is_file()

    def initialise(self, password: str) -> bytes:
        """First-launch path. Returns the freshly-derived master key.

        Refuses to overwrite an existing master.json — caller must delete the
        file explicitly to reset (this is intentional: an accidental
        re-initialisation would orphan every existing campaign DB).
        """

        if self.is_initialised():
            raise FileExistsError(f"master file already exists at {self._path}")

        salt = secrets.token_bytes(SALT_BYTES)
        master_key = self._kdf.derive(password, salt)
        verifier_blob = encrypt_blob(_VERIFIER_PLAINTEXT, master_key)

        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write to avoid leaving a half-written master.json behind.
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(MasterFile(salt=salt, verifier_blob=verifier_blob, kdf=self._kdf).to_json())
        os.chmod(tmp, 0o600)
        os.replace(tmp, self._path)
        return master_key

    def verify(self, password: str) -> bytes:
        """Subsequent-launch path. Raises :class:`WrongPassword` on failure."""

        if not self.is_initialised():
            raise FileNotFoundError(f"master file missing at {self._path}")

        master_file = MasterFile.from_json(self._path.read_text())
        candidate_key = master_file.kdf.derive(password, master_file.salt)
        try:
            plaintext = decrypt_blob(master_file.verifier_blob, candidate_key)
        except Exception as exc:  # noqa: BLE001 — narrow on purpose: any failure = wrong key
            raise WrongPassword("master password did not unlock the verifier") from exc
        if plaintext != _VERIFIER_PLAINTEXT:
            raise WrongPassword("verifier plaintext mismatch")
        return candidate_key
