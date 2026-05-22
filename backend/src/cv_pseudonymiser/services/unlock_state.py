"""In-memory holder for the unlocked master key.

The master key never touches disk. Once the user locks the app (or the
process exits) it is gone, and every campaign DB becomes unreadable until
the next unlock. The store layer reads from here on every operation.

A sliding 5-minute idle timeout guards against an unlocked tab being left
behind. Every gated request calls :meth:`require`, which validates the key
and slides the window forward. :meth:`is_unlocked` checks expiry without
sliding so background polls of the auth-state endpoint can't keep a stale
session alive indefinitely.
"""

from __future__ import annotations

import threading
import time
from typing import Callable


class NotUnlocked(RuntimeError):
    """Raised when an operation that needs the master key is attempted while locked."""


# Five minutes: long enough to read a CV and mark missed PII, short enough
# that a forgotten tab is contained on the timescale of a coffee break.
DEFAULT_IDLE_TIMEOUT_SECONDS = 300


class UnlockState:
    def __init__(
        self,
        *,
        idle_timeout_seconds: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
        time_func: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.Lock()
        self._key: bytes | None = None
        self._last_activity_at: float | None = None
        self._idle_timeout_seconds = idle_timeout_seconds
        # Monotonic is immune to wall-clock jumps (NTP, DST) — a stepped
        # system clock can't lengthen the window. Injected so tests can
        # fake the clock without monkeypatching the global `time` module.
        self._time_func = time_func

    @property
    def idle_timeout_seconds(self) -> float:
        return self._idle_timeout_seconds

    def is_unlocked(self) -> bool:
        """Return True iff a valid (un-expired) master key is held.

        Does **not** slide the window — this is the predicate behind
        ``GET /api/auth/state``, which the frontend may poll silently.
        Sliding here would defeat the whole point of the auto-lock.
        """

        with self._lock:
            return self._is_active_locked()

    def set(self, key: bytes) -> None:
        if not isinstance(key, (bytes, bytearray)) or len(key) != 32:
            raise ValueError("master key must be 32 bytes")
        with self._lock:
            self._key = bytes(key)
            self._last_activity_at = self._time_func()

    def clear(self) -> None:
        with self._lock:
            # Dropping the reference is the best we can do — Python's
            # immutable bytes and the GC make in-place zeroisation
            # impossible from pure Python.
            self._key = None
            self._last_activity_at = None

    def require(self) -> bytes:
        """Return the master key for an authenticated operation.

        Raises :class:`NotUnlocked` if the key is missing OR if more than
        ``idle_timeout_seconds`` have passed since the last call. On a
        successful return the activity timestamp is refreshed, sliding the
        auto-lock window forward by the full timeout.
        """

        with self._lock:
            if not self._is_active_locked():
                # "Never unlocked" and "expired" both surface as 401 — one
                # exception type keeps the gated-endpoint dependency simple.
                self._key = None
                self._last_activity_at = None
                raise NotUnlocked(
                    "the application is locked — call /api/unlock first"
                )
            self._last_activity_at = self._time_func()
            assert self._key is not None  # invariant: _is_active_locked() was True
            return self._key

    def seconds_until_idle_lock(self) -> float | None:
        """Seconds remaining before auto-lock if no further activity.

        Returns ``None`` while locked.
        """

        with self._lock:
            if not self._is_active_locked():
                return None
            elapsed = self._time_func() - (self._last_activity_at or 0.0)
            return max(0.0, self._idle_timeout_seconds - elapsed)

    # -- internals ---------------------------------------------------------

    def _is_active_locked(self) -> bool:
        """Caller must hold ``self._lock``. True iff a non-expired key is held."""

        if self._key is None or self._last_activity_at is None:
            return False
        return (self._time_func() - self._last_activity_at) <= self._idle_timeout_seconds


_singleton: UnlockState | None = None


def get_unlock_state() -> UnlockState:
    global _singleton
    if _singleton is None:
        _singleton = UnlockState()
    return _singleton


def reset_for_tests() -> None:
    """Test-only: forget the cached singleton so tests start with a fresh state."""

    global _singleton
    _singleton = None
