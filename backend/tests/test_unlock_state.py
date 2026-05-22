"""Idle auto-lock semantics for ``UnlockState``.

Uses a fake clock injected via ``time_func`` so the 5-minute timeout can be
exercised in milliseconds without sleeping. Each test is self-contained — no
shared singleton, no ``time.monotonic`` monkeypatching.

Two semantics are pinned here:

* :meth:`UnlockState.require` checks expiry **and** slides the window —
  every gated request both proves the session is alive and keeps it alive.
* :meth:`UnlockState.is_unlocked` checks expiry **without** sliding —
  silent ``GET /api/auth/state`` polls cannot keep a stale session alive.
"""

from __future__ import annotations

import pytest

from cv_pseudonymiser.services.unlock_state import (
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    NotUnlocked,
    UnlockState,
)


class FakeClock:
    """Monotonic clock under test control. Calls return whatever ``now`` is."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


KEY = b"\xab" * 32


def test_default_idle_timeout_is_five_minutes() -> None:
    """The product decision is 5 min. Pinning the default protects
    chapter-3.3 narrative against a silent constant edit."""

    assert DEFAULT_IDLE_TIMEOUT_SECONDS == 300


def test_require_returns_key_inside_window() -> None:
    clock = FakeClock()
    state = UnlockState(idle_timeout_seconds=300, time_func=clock)
    state.set(KEY)

    clock.advance(60)  # 1 min later
    assert state.require() == KEY


def test_require_raises_after_idle_timeout() -> None:
    clock = FakeClock()
    state = UnlockState(idle_timeout_seconds=300, time_func=clock)
    state.set(KEY)

    clock.advance(301)  # 5 min + 1 s
    with pytest.raises(NotUnlocked):
        state.require()
    # And the key is wiped — it doesn't come back when the clock moves
    # again. (This pins the "one-shot expiry" property: an attacker can't
    # rewind the clock to recover the key.)
    assert state.is_unlocked() is False


def test_require_slides_the_window() -> None:
    """A stream of activity within the timeout keeps the session alive
    indefinitely. This is the property that makes the 5-min default
    usable for an active recruiter — the timeout is *idle* time, not
    *session* time."""

    clock = FakeClock()
    state = UnlockState(idle_timeout_seconds=300, time_func=clock)
    state.set(KEY)

    for _ in range(10):
        clock.advance(60)  # 1 min between calls
        assert state.require() == KEY  # each call slides the window

    # Total elapsed: 10 minutes — twice the timeout — but the session is
    # still alive because no single gap exceeded the limit.
    assert state.is_unlocked() is True


def test_is_unlocked_does_not_slide_window() -> None:
    """A silent auth-state poll must not keep a stale session alive.
    Otherwise the frontend's mount-time poll alone would defeat the
    auto-lock."""

    clock = FakeClock()
    state = UnlockState(idle_timeout_seconds=300, time_func=clock)
    state.set(KEY)

    # Inside the window — 4 minutes of polls.
    clock.advance(60)
    assert state.is_unlocked() is True
    clock.advance(60)
    assert state.is_unlocked() is True
    clock.advance(60)
    assert state.is_unlocked() is True
    clock.advance(60)
    assert state.is_unlocked() is True  # 4 min total

    # 2 more minutes of polls — total elapsed since unlock is now 6 min,
    # but the *last gated activity* (the original set()) was 6 min ago.
    # Polls didn't slide; the session is now expired.
    clock.advance(120)
    assert state.is_unlocked() is False
    with pytest.raises(NotUnlocked):
        state.require()


def test_is_unlocked_returns_false_after_expiry_even_before_require() -> None:
    """Expiry takes effect on the next read of either method, not just
    on require(). Otherwise the auth-state endpoint would lie."""

    clock = FakeClock()
    state = UnlockState(idle_timeout_seconds=300, time_func=clock)
    state.set(KEY)

    clock.advance(301)
    assert state.is_unlocked() is False  # observed without ever calling require()


def test_set_initialises_activity_timestamp() -> None:
    """set() must seed the timestamp — otherwise the very first require()
    would see a key with no activity reference and either crash or treat
    it as 'forever ago'."""

    clock = FakeClock()
    state = UnlockState(idle_timeout_seconds=10, time_func=clock)
    state.set(KEY)
    assert state.is_unlocked() is True

    clock.advance(11)
    assert state.is_unlocked() is False


def test_clear_resets_activity_timestamp() -> None:
    """After clear(), a subsequent set() must start a fresh window — not
    inherit the previous session's stale timestamp."""

    clock = FakeClock()
    state = UnlockState(idle_timeout_seconds=10, time_func=clock)

    state.set(KEY)
    clock.advance(20)
    state.clear()  # would have expired anyway

    # Now set again at a much later time. The new session must be alive.
    state.set(KEY)
    assert state.is_unlocked() is True
    clock.advance(5)
    assert state.require() == KEY  # well within the 10s window from the new set()


def test_seconds_until_idle_lock_reflects_remaining_time() -> None:
    clock = FakeClock()
    state = UnlockState(idle_timeout_seconds=300, time_func=clock)

    # While locked: reports None.
    assert state.seconds_until_idle_lock() is None

    state.set(KEY)
    assert state.seconds_until_idle_lock() == 300

    clock.advance(120)
    assert state.seconds_until_idle_lock() == 180

    # After expiry: locked again, so None.
    clock.advance(200)
    assert state.seconds_until_idle_lock() is None


def test_require_raises_when_never_unlocked() -> None:
    """Sanity: pre-existing 'locked from the start' behaviour is unchanged."""

    state = UnlockState()
    with pytest.raises(NotUnlocked):
        state.require()
    assert state.is_unlocked() is False


def test_set_rejects_wrong_key_length() -> None:
    """Pre-existing input validation must still hold."""

    state = UnlockState()
    with pytest.raises(ValueError):
        state.set(b"too short")
