"""Real master-password unlock and auth-state introspection."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from ..services.crypto import MasterAuth, WrongPassword
from ..services.store import get_data_dir
from ..services.unlock_state import get_unlock_state
from ._deps import require_unlocked

router = APIRouter(prefix="/api", tags=["auth"])


class AuthState(BaseModel):
    initialised: bool = Field(
        description="True if a master password has already been set on this machine.",
    )
    locked: bool = Field(description="True if the application currently has no master key in memory.")


class UnlockRequest(BaseModel):
    password: str = Field(min_length=1)
    confirm: str | None = Field(
        default=None,
        description=(
            "Required only on first launch (when initialised is False) — "
            "must match `password` exactly."
        ),
    )


class UnlockResponse(BaseModel):
    ok: bool
    initialised: bool


def _master_auth() -> MasterAuth:
    return MasterAuth(get_data_dir())


@router.get("/auth/state", response_model=AuthState)
def auth_state() -> AuthState:
    return AuthState(
        initialised=_master_auth().is_initialised(),
        locked=not get_unlock_state().is_unlocked(),
    )


@router.post("/unlock", response_model=UnlockResponse)
def unlock(request: UnlockRequest) -> UnlockResponse:
    auth = _master_auth()
    state = get_unlock_state()

    if not auth.is_initialised():
        if not request.confirm or request.confirm != request.password:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="On first launch, password and confirm must be supplied and match.",
            )
        master_key = auth.initialise(request.password)
        state.set(master_key)
        return UnlockResponse(ok=True, initialised=True)

    try:
        master_key = auth.verify(request.password)
    except WrongPassword as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Wrong master password.",
        ) from exc
    state.set(master_key)
    return UnlockResponse(ok=True, initialised=True)


@router.post("/lock")
def lock() -> dict[str, bool]:
    get_unlock_state().clear()
    return {"ok": True}


@router.post(
    "/heartbeat",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_unlocked)],
)
def heartbeat() -> None:
    """No-op endpoint whose only purpose is to slide the idle window via
    ``require_unlocked``.

    The frontend pings it on real interaction (mouse / keyboard / scroll)
    so long passive reads — e.g. studying a CV before marking missed PII —
    don't trip the auto-lock. When interaction stops, so do the heartbeats,
    and the 5-min timer fires as designed.
    """

    return None
