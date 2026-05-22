"""Shared FastAPI dependencies for the API layer."""

from __future__ import annotations

from fastapi import HTTPException, status

from ..services.unlock_state import NotUnlocked, get_unlock_state


def require_unlocked() -> None:
    """Reject the request with 401 if locked; otherwise slide the idle
    window forward.

    Calling ``require()`` here (rather than just checking ``is_unlocked()``)
    means every gated request counts as activity, even on handlers that
    don't touch the store — so reading a CV in the results tab without
    clicking anything new keeps the session alive. Silent ``auth/state``
    polls still use ``is_unlocked()`` directly and don't slide the window.
    """

    try:
        get_unlock_state().require()
    except NotUnlocked as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Application is locked. POST /api/unlock first.",
        ) from exc
