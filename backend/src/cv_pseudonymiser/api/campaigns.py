"""Campaign CRUD endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from ..models import Campaign, CampaignCreate, EntityType
from ..models.applicant import Applicant
from ..services.store import (
    CampaignAlreadyExists,
    CampaignNotFound,
    CampaignStore,
    get_store,
)
from ._deps import require_unlocked

router = APIRouter(
    prefix="/api/campaigns",
    tags=["campaigns"],
    dependencies=[Depends(require_unlocked)],
)


@router.get("", response_model=list[Campaign])
def list_campaigns(store: CampaignStore = Depends(get_store)) -> list[Campaign]:
    return store.list()


@router.post("", response_model=Campaign, status_code=status.HTTP_201_CREATED)
def create_campaign(
    payload: CampaignCreate,
    store: CampaignStore = Depends(get_store),
) -> Campaign:
    try:
        return store.create(payload.id, payload.name)
    except CampaignAlreadyExists as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Campaign '{exc.args[0]}' already exists.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc


@router.get("/{campaign_id}", response_model=Campaign)
def get_campaign(campaign_id: str, store: CampaignStore = Depends(get_store)) -> Campaign:
    try:
        return store.get(campaign_id)
    except CampaignNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/{campaign_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_campaign(campaign_id: str, store: CampaignStore = Depends(get_store)) -> None:
    store.delete(campaign_id)


@router.get("/{campaign_id}/applicants", response_model=list[Applicant])
def list_applicants(
    campaign_id: str,
    store: CampaignStore = Depends(get_store),
) -> list[Applicant]:
    """Return full applicants including identifier rows.

    The unlocked HR user already has access to the original PII via the
    re-identification flow; surfacing identifiers here lets the Results tab
    render the manual-mark / undo controls without an extra round-trip.
    """

    try:
        return store.list_applicants(campaign_id)
    except CampaignNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


class ManualIdentifierRequest(BaseModel):
    """Body for the manual-mark endpoint.

    ``start`` / ``end`` are character offsets into the applicant's current
    pseudonymised_text. The selected slice must not overlap any existing
    ``[TYPE_NN]`` slot — see ``CampaignDB.add_manual_identifier``.
    """

    type: EntityType
    start: int = Field(ge=0)
    end: int = Field(ge=1)


@router.post(
    "/{campaign_id}/applicants/{pseudonym_id}/manual-identifier",
    response_model=Applicant,
)
def add_manual_identifier(
    campaign_id: str,
    pseudonym_id: int,
    payload: ManualIdentifierRequest,
    store: CampaignStore = Depends(get_store),
) -> Applicant:
    try:
        return store.add_manual_identifier(
            campaign_id,
            pseudonym_id=pseudonym_id,
            entity_type=payload.type,
            start=payload.start,
            end=payload.end,
        )
    except CampaignNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Applicant {exc.args[0]} not found in campaign '{campaign_id}'.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc


@router.delete(
    "/{campaign_id}/applicants/{pseudonym_id}/identifiers/{identifier_id}",
    response_model=Applicant,
)
def delete_manual_identifier(
    campaign_id: str,
    pseudonym_id: int,
    identifier_id: int,
    store: CampaignStore = Depends(get_store),
) -> Applicant:
    """Undo a manual mark — only rows with ``is_manual = True``."""

    try:
        return store.delete_manual_identifier(
            campaign_id,
            pseudonym_id=pseudonym_id,
            identifier_id=identifier_id,
        )
    except CampaignNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Identifier {exc.args[0]} not found in campaign '{campaign_id}'.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
