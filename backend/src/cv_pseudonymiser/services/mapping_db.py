"""One SQLCipher-encrypted SQLite per recruitment campaign.

Each campaign DB lives at ``<data_dir>/campaigns/<id>.enc.db``. SQLCipher
encrypts the whole file — there's no plaintext header, and a wrong key is
rejected with ``DatabaseError: file is not a database``.

We pass the Argon2id-derived 32-byte master key to SQLCipher as a raw key
via ``PRAGMA key = "x'<hex>'"``. SQLCipher then runs its own per-DB PBKDF2
with a salt stored in the DB header to produce the page-level AES-256 key.
So each campaign DB has its own AES key, with its own salt, without us
running Argon2id more than once per session.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path

import sqlcipher3

from ..models import EntityType
from ..models.applicant import Applicant, IdentifierMapping

# Matches slot tokens like [NAME_1], [PHONE_42] etc. Used by the manual-mark
# path to reject selections that overlap existing slots.
_SLOT_PATTERN = re.compile(r"\[[A-Z]+_\d+\]")


def _migrate_identifiers(conn: sqlcipher3.Connection) -> None:
    """In-place migration: ensure ``identifiers.is_manual`` exists.

    Older campaign DBs don't have this column; run on every
    ``open()`` so existing campaign DBs pick it up transparently. Cheap —
    one PRAGMA per request, single-row result.
    """

    cols = {row["name"] for row in conn.execute("PRAGMA table_info(identifiers)")}
    if "is_manual" not in cols:
        conn.execute(
            "ALTER TABLE identifiers ADD COLUMN is_manual INTEGER NOT NULL DEFAULT 0"
        )


def _migrate_cloud_response(conn: sqlcipher3.Connection) -> None:
    """Ensure the single-row ``cloud_response`` table exists. Campaigns
    created before the persisted-re-identification change don't have it.
    """

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cloud_response (
            id                INTEGER PRIMARY KEY CHECK (id = 1),
            raw               BLOB NOT NULL,
            original_filename TEXT NOT NULL,
            uploaded_at       TEXT NOT NULL
        )
        """
    )

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS applicants (
    pseudonym_id        INTEGER PRIMARY KEY,
    source_filename     TEXT NOT NULL,
    pseudonymised_text  TEXT NOT NULL,
    created_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS identifiers (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    pseudonym_id      INTEGER NOT NULL REFERENCES applicants(pseudonym_id) ON DELETE CASCADE,
    type              TEXT NOT NULL,
    slot              TEXT NOT NULL,
    value             TEXT NOT NULL,
    is_manual         INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_identifiers_pseudonym ON identifiers(pseudonym_id);

CREATE TABLE IF NOT EXISTS cloud_response (
    id                INTEGER PRIMARY KEY CHECK (id = 1),
    raw               BLOB NOT NULL,
    original_filename TEXT NOT NULL,
    uploaded_at       TEXT NOT NULL
);
"""


class CampaignDBError(RuntimeError):
    """Wraps SQLCipher errors to keep the API layer driver-agnostic."""


def _format_key_pragma(master_key: bytes) -> str:
    """SQLCipher accepts a raw key as ``PRAGMA key = "x'<hex>'"``."""

    if len(master_key) != 32:
        raise ValueError("master key must be 32 bytes")
    return f"x'{master_key.hex()}'"


def _connect(path: Path, master_key: bytes) -> sqlcipher3.Connection:
    conn = sqlcipher3.connect(str(path))
    conn.row_factory = sqlcipher3.Row
    try:
        conn.execute(f"PRAGMA key = \"{_format_key_pragma(master_key)}\"")
        conn.execute("PRAGMA cipher_page_size = 4096")
        conn.execute("PRAGMA foreign_keys = ON")
    except Exception:
        conn.close()
        raise
    return conn


class CampaignDB:
    """Lifecycle wrapper for one campaign's encrypted SQLite file."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def exists(self) -> bool:
        return self._path.is_file()

    # -- lifecycle ---------------------------------------------------------

    def create(self, master_key: bytes, name: str, status: str) -> None:
        """First-time creation. Writes schema + meta row inside the encrypted DB."""

        if self.exists:
            raise CampaignDBError(f"campaign DB already exists at {self._path}")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = _connect(self._path, master_key)
        try:
            conn.executescript(_SCHEMA)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?), (?, ?)",
                ("name", name, "status", status),
            )
            conn.commit()
        finally:
            conn.close()

    @contextmanager
    def open(self, master_key: bytes):
        """Context-managed read/write connection.

        We intentionally open a fresh connection per call. Throughput is
        dominated by Argon2id at unlock; per-call connect overhead is sub-ms.
        """

        if not self.exists:
            raise CampaignDBError(f"campaign DB not found at {self._path}")
        conn = _connect(self._path, master_key)
        try:
            # Force an integrity check by reading from sqlite_master. SQLCipher
            # only validates the key on the first read.
            try:
                conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
            except sqlcipher3.DatabaseError as exc:
                raise CampaignDBError(
                    f"could not open {self._path.name} — wrong master key?"
                ) from exc
            _migrate_identifiers(conn)
            _migrate_cloud_response(conn)
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -- meta --------------------------------------------------------------

    def get_meta(self, master_key: bytes) -> dict[str, str]:
        with self.open(master_key) as conn:
            rows = conn.execute("SELECT key, value FROM meta").fetchall()
        return {r["key"]: r["value"] for r in rows}

    def set_status(self, master_key: bytes, status: str) -> None:
        with self.open(master_key) as conn:
            conn.execute("UPDATE meta SET value = ? WHERE key = 'status'", (status,))

    def set_name(self, master_key: bytes, name: str) -> None:
        with self.open(master_key) as conn:
            conn.execute("UPDATE meta SET value = ? WHERE key = 'name'", (name,))

    # -- applicants --------------------------------------------------------

    def applicant_count(self, master_key: bytes) -> int:
        with self.open(master_key) as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM applicants").fetchone()
        return int(row["n"])

    def next_pseudonym_id(self, master_key: bytes) -> int:
        with self.open(master_key) as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(pseudonym_id), 0) AS m FROM applicants"
            ).fetchone()
        return int(row["m"]) + 1

    def add_applicant(self, master_key: bytes, applicant: Applicant) -> None:
        with self.open(master_key) as conn:
            conn.execute(
                """
                INSERT INTO applicants(pseudonym_id, source_filename, pseudonymised_text)
                VALUES (?, ?, ?)
                """,
                (
                    applicant.pseudonym_id,
                    applicant.source_filename,
                    applicant.pseudonymised_text,
                ),
            )
            conn.executemany(
                """
                INSERT INTO identifiers(pseudonym_id, type, slot, value, is_manual)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        applicant.pseudonym_id,
                        ident.type.value,
                        ident.slot,
                        ident.value,
                        1 if ident.is_manual else 0,
                    )
                    for ident in applicant.identifiers
                ],
            )

    def list_applicants(self, master_key: bytes) -> list[Applicant]:
        with self.open(master_key) as conn:
            applicant_rows = conn.execute(
                """
                SELECT pseudonym_id, source_filename, pseudonymised_text
                FROM applicants
                ORDER BY pseudonym_id
                """
            ).fetchall()
            ident_rows = conn.execute(
                "SELECT id, pseudonym_id, type, slot, value, is_manual "
                "FROM identifiers ORDER BY id"
            ).fetchall()

        idents_by_pid: dict[int, list[IdentifierMapping]] = {}
        for r in ident_rows:
            idents_by_pid.setdefault(r["pseudonym_id"], []).append(
                IdentifierMapping(
                    id=r["id"],
                    type=EntityType(r["type"]),
                    slot=r["slot"],
                    value=r["value"],
                    is_manual=bool(r["is_manual"]),
                )
            )

        return [
            Applicant(
                pseudonym_id=r["pseudonym_id"],
                source_filename=r["source_filename"],
                pseudonymised_text=r["pseudonymised_text"],
                identifiers=idents_by_pid.get(r["pseudonym_id"], []),
            )
            for r in applicant_rows
        ]

    def add_manual_identifier(
        self,
        master_key: bytes,
        *,
        pseudonym_id: int,
        entity_type: EntityType,
        start: int,
        end: int,
    ) -> Applicant:
        """Manually mark a PII span, or extend an existing slot.

        Behaviour depends on whether the selection ``[start, end)`` contains
        existing slot tokens:

        * **0 slots** — treats the selection as a new identifier. Validates
          the value is non-empty, splices the slot in, and INSERTs a new
          identifier row with ``is_manual = 1``.
        * **1 slot of the matching type** — treats the selection as an
          *extension* of that slot. Concatenates the literal characters
          before/after the slot to the existing mapping value, replaces the
          whole selection with just the slot, and flips ``is_manual = 1``
          on the row. Refuses if multiple identifier rows share the slot
          (ambiguous which one to extend).
        * **1 slot of a different type, or 2+ slots** — refused; the user
          must do these one at a time / in matching types.

        Selections that *partially* overlap a slot are always refused.

        Returns the fully refreshed :class:`Applicant`. Raises
        :class:`KeyError` if the pseudonym_id is unknown, :class:`ValueError`
        for offset/overlap/empty-span/ambiguity errors.
        """

        if start < 0 or end <= start:
            raise ValueError("invalid offsets: start must be >=0 and end must be > start")

        slot = f"[{entity_type.value}_{pseudonym_id}]"

        with self.open(master_key) as conn:
            row = conn.execute(
                "SELECT pseudonymised_text FROM applicants WHERE pseudonym_id = ?",
                (pseudonym_id,),
            ).fetchone()
            if row is None:
                raise KeyError(pseudonym_id)
            text: str = row["pseudonymised_text"]

            if end > len(text):
                raise ValueError(
                    f"offsets out of bounds: end={end} > text length {len(text)}"
                )

            # Classify slots in the neighbourhood of [start, end).
            slots_inside: list[re.Match[str]] = []
            for match in _SLOT_PATTERN.finditer(text):
                fully_inside = start <= match.start() and match.end() <= end
                overlap = match.start() < end and start < match.end()
                if fully_inside:
                    slots_inside.append(match)
                elif overlap:
                    raise ValueError(
                        f"selected span partially overlaps existing slot "
                        f"{match.group(0)} at [{match.start()}, {match.end()}) — "
                        f"select the whole slot to extend it, or move the selection."
                    )

            if len(slots_inside) > 1:
                raise ValueError(
                    "selection contains multiple slots; extend one at a time."
                )

            if len(slots_inside) == 1:
                existing_match = slots_inside[0]
                existing_slot = existing_match.group(0)
                if not existing_slot.startswith(f"[{entity_type.value}_"):
                    raise ValueError(
                        f"selection contains {existing_slot}, but the requested type "
                        f"is {entity_type.value} — pick the matching button to extend."
                    )
                # Ambiguity guard — multiple rows share this slot, so we
                # can't tell which mapping value to extend.
                rows_for_slot = conn.execute(
                    "SELECT id FROM identifiers "
                    "WHERE pseudonym_id = ? AND slot = ?",
                    (pseudonym_id, existing_slot),
                ).fetchall()
                if len(rows_for_slot) != 1:
                    raise ValueError(
                        f"cannot extend {existing_slot}: {len(rows_for_slot)} identifier "
                        f"row(s) share this slot, so the extension target is ambiguous. "
                        f"Mark the additional span as a separate identifier instead."
                    )

                prefix = text[start:existing_match.start()]
                suffix = text[existing_match.end():end]
                if not (prefix or suffix):
                    raise ValueError(
                        "selection is exactly the existing slot — nothing to extend."
                    )

                conn.execute(
                    "UPDATE identifiers SET value = ? || value || ?, is_manual = 1 "
                    "WHERE id = ?",
                    (prefix, suffix, rows_for_slot[0]["id"]),
                )
                new_text = text[:start] + existing_slot + text[end:]
                conn.execute(
                    "UPDATE applicants SET pseudonymised_text = ? WHERE pseudonym_id = ?",
                    (new_text, pseudonym_id),
                )
            else:
                # New mark — no existing slot in the selection.
                value = text[start:end]
                if not value.strip():
                    raise ValueError("selected span is empty or whitespace-only")
                new_text = text[:start] + slot + text[end:]
                conn.execute(
                    "UPDATE applicants SET pseudonymised_text = ? WHERE pseudonym_id = ?",
                    (new_text, pseudonym_id),
                )
                conn.execute(
                    """
                    INSERT INTO identifiers(pseudonym_id, type, slot, value, is_manual)
                    VALUES (?, ?, ?, ?, 1)
                    """,
                    (pseudonym_id, entity_type.value, slot, value),
                )

        return self._read_applicant(master_key, pseudonym_id)

    def delete_manual_identifier(
        self,
        master_key: bytes,
        *,
        pseudonym_id: int,
        identifier_id: int,
    ) -> Applicant:
        """Undo a manually-marked identifier.

        Restores the row's value back into the pseudonymised text by replacing
        the **last** occurrence of its slot, then deletes the row. Limited to
        rows with ``is_manual = 1`` — undoing LLM-detected rows would expose
        original PII the HR user never selected.

        Raises :class:`KeyError` if the campaign / applicant / identifier is
        not found, and :class:`ValueError` if the row is not a manual one or
        the slot can no longer be found in the text (shouldn't happen unless
        the DB is hand-edited).
        """

        with self.open(master_key) as conn:
            row = conn.execute(
                "SELECT id, pseudonym_id, slot, value, is_manual FROM identifiers "
                "WHERE id = ? AND pseudonym_id = ?",
                (identifier_id, pseudonym_id),
            ).fetchone()
            if row is None:
                raise KeyError(identifier_id)
            if not row["is_manual"]:
                raise ValueError(
                    "cannot undo this identifier — only manually-marked rows can be removed."
                )

            applicant_row = conn.execute(
                "SELECT pseudonymised_text FROM applicants WHERE pseudonym_id = ?",
                (pseudonym_id,),
            ).fetchone()
            if applicant_row is None:
                raise KeyError(pseudonym_id)
            text: str = applicant_row["pseudonymised_text"]

            slot: str = row["slot"]
            slot_pos = text.rfind(slot)
            if slot_pos < 0:
                raise ValueError(
                    f"slot {slot} no longer present in the pseudonymised text — "
                    f"nothing to restore."
                )

            new_text = text[:slot_pos] + row["value"] + text[slot_pos + len(slot):]
            conn.execute(
                "UPDATE applicants SET pseudonymised_text = ? WHERE pseudonym_id = ?",
                (new_text, pseudonym_id),
            )
            conn.execute("DELETE FROM identifiers WHERE id = ?", (identifier_id,))

        return self._read_applicant(master_key, pseudonym_id)

    def _read_applicant(self, master_key: bytes, pseudonym_id: int) -> Applicant:
        with self.open(master_key) as conn:
            applicant_row = conn.execute(
                "SELECT pseudonym_id, source_filename, pseudonymised_text "
                "FROM applicants WHERE pseudonym_id = ?",
                (pseudonym_id,),
            ).fetchone()
            if applicant_row is None:
                raise KeyError(pseudonym_id)
            ident_rows = conn.execute(
                "SELECT id, type, slot, value, is_manual FROM identifiers "
                "WHERE pseudonym_id = ? ORDER BY id",
                (pseudonym_id,),
            ).fetchall()

        return Applicant(
            pseudonym_id=applicant_row["pseudonym_id"],
            source_filename=applicant_row["source_filename"],
            pseudonymised_text=applicant_row["pseudonymised_text"],
            identifiers=[
                IdentifierMapping(
                    id=r["id"],
                    type=EntityType(r["type"]),
                    slot=r["slot"],
                    value=r["value"],
                    is_manual=bool(r["is_manual"]),
                )
                for r in ident_rows
            ],
        )

    # -- cloud-response persistence ---------------------------------------

    def set_cloud_response(
        self,
        master_key: bytes,
        *,
        raw: bytes,
        original_filename: str,
        uploaded_at: str,
    ) -> None:
        """Replace the stored cloud-response file. One row total — repeat
        uploads overwrite the previous bytes (the cloud verdicts are the
        durable artefact; we don't keep history)."""

        with self.open(master_key) as conn:
            conn.execute(
                """
                INSERT INTO cloud_response(id, raw, original_filename, uploaded_at)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    raw = excluded.raw,
                    original_filename = excluded.original_filename,
                    uploaded_at = excluded.uploaded_at
                """,
                (raw, original_filename, uploaded_at),
            )

    def get_cloud_response(
        self, master_key: bytes
    ) -> tuple[bytes, str, str] | None:
        """Return ``(raw, original_filename, uploaded_at)`` or ``None`` if
        no cloud response has been uploaded for this campaign yet."""

        with self.open(master_key) as conn:
            row = conn.execute(
                "SELECT raw, original_filename, uploaded_at FROM cloud_response "
                "WHERE id = 1"
            ).fetchone()
        if row is None:
            return None
        return bytes(row["raw"]), row["original_filename"], row["uploaded_at"]

    def clear_cloud_response(self, master_key: bytes) -> None:
        with self.open(master_key) as conn:
            conn.execute("DELETE FROM cloud_response WHERE id = 1")

    def delete_file(self) -> None:
        """Right-to-erasure: remove the encrypted DB from disk."""

        if self._path.is_file():
            self._path.unlink()
