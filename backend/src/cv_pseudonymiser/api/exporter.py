"""JSON export and re-identification join."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel

from ..models import CampaignStatus
from ..services.store import CampaignNotFound, CampaignStore, get_store
from ._deps import require_unlocked

router = APIRouter(
    prefix="/api/campaigns",
    tags=["export"],
    dependencies=[Depends(require_unlocked)],
)


class ExportApplicant(BaseModel):
    applicant_id: int
    pseudonymised_text: str


class ExportPayload(BaseModel):
    campaign_id: str
    applicants: list[ExportApplicant]


@router.get("/{campaign_id}/export")
def export_pseudonymised_json(
    campaign_id: str,
    store: CampaignStore = Depends(get_store),
) -> Response:
    try:
        applicants = store.list_applicants(campaign_id)
    except CampaignNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    payload = ExportPayload(
        campaign_id=campaign_id,
        applicants=[
            ExportApplicant(
                applicant_id=a.pseudonym_id,
                pseudonymised_text=a.pseudonymised_text,
            )
            for a in applicants
        ],
    )

    filename = f"pseudonymised_{campaign_id}.json"
    return Response(
        content=payload.model_dump_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


class JoinedRow(BaseModel):
    applicant_id: int
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    address: str | None = None
    dob: str | None = None
    cloud_fields: dict[str, str]


class ReidentifyResult(BaseModel):
    rows: list[JoinedRow]
    matched: int
    unmatched_pseudonym_ids: list[int] = []
    # Metadata about the stored cloud response that produced these rows.
    # Populated by both POST /reidentify (after persisting the new file) and
    # GET /reidentified (replayed from the stored bytes). ``None`` only when
    # GET is called before any cloud response has ever been uploaded.
    last_response_filename: str | None = None
    last_response_uploaded_at: str | None = None


def _join_cloud_response(
    *,
    campaign_id: str,
    raw: bytes,
    filename: str,
    store: CampaignStore,
) -> tuple[list[JoinedRow], list[int]]:
    """Parse the cloud response bytes and join them against the (unlocked)
    mapping table. Returns ``(rows, unmatched_pseudonym_ids)``.

    Pure function over the store interface — used by both the upload path
    and the replay path so the join semantics stay in one place.
    """

    try:
        applicants = store.list_applicants(campaign_id)
    except CampaignNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    cloud_rows = _parse_cloud_response(raw, filename)

    by_pid = {a.pseudonym_id: a for a in applicants}
    rows: list[JoinedRow] = []
    matched_ids: set[int] = set()

    for cloud_row in cloud_rows:
        try:
            pid = int(cloud_row.pop("applicant_id"))
        except (KeyError, ValueError):
            continue
        applicant = by_pid.get(pid)
        if applicant is None:
            continue
        matched_ids.add(pid)

        identifier_by_type = {ident.type.value: ident.value for ident in applicant.identifiers}

        rows.append(
            JoinedRow(
                applicant_id=pid,
                name=identifier_by_type.get("NAME"),
                email=identifier_by_type.get("EMAIL"),
                phone=identifier_by_type.get("PHONE"),
                address=identifier_by_type.get("ADDRESS"),
                dob=identifier_by_type.get("DOB"),
                cloud_fields={k: str(v) for k, v in cloud_row.items()},
            )
        )

    unmatched = sorted(by_pid.keys() - matched_ids)
    return rows, unmatched


@router.post("/{campaign_id}/reidentify", response_model=ReidentifyResult)
async def reidentify(
    campaign_id: str,
    cloud_response: UploadFile = File(...),
    store: CampaignStore = Depends(get_store),
) -> ReidentifyResult:
    raw = await cloud_response.read()
    filename = cloud_response.filename or "cloud_response"
    rows, unmatched = _join_cloud_response(
        campaign_id=campaign_id, raw=raw, filename=filename, store=store
    )

    if rows:
        # Persist the cloud bytes inside the encrypted DB so the next visit
        # to this campaign can replay the join without re-uploading the file.
        # Only keep the response when at least one row joined — an all-misses
        # upload is almost certainly a wrong-file mistake.
        uploaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            store.set_cloud_response(
                campaign_id,
                raw=raw,
                original_filename=filename,
                uploaded_at=uploaded_at,
            )
        except CampaignNotFound as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc
        store.mark_status(campaign_id, CampaignStatus.REIDENTIFIED)
        return ReidentifyResult(
            rows=rows,
            matched=len(rows),
            unmatched_pseudonym_ids=unmatched,
            last_response_filename=filename,
            last_response_uploaded_at=uploaded_at,
        )

    return ReidentifyResult(rows=rows, matched=0, unmatched_pseudonym_ids=unmatched)


@router.get("/{campaign_id}/reidentified", response_model=ReidentifyResult)
def get_reidentified(
    campaign_id: str,
    store: CampaignStore = Depends(get_store),
) -> ReidentifyResult:
    """Replay the most recent re-identification from the stored cloud
    response. Returns 404 if no cloud response has been uploaded yet.

    The join itself is recomputed against the *current* mapping table —
    so manual marks added after the upload show up here too. The cloud
    bytes are the durable artefact; the mapping is the source of truth.
    """

    try:
        stored = store.get_cloud_response(campaign_id)
    except CampaignNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if stored is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No cloud-AI response has been uploaded for this campaign yet.",
        )

    raw, filename, uploaded_at = stored
    rows, unmatched = _join_cloud_response(
        campaign_id=campaign_id, raw=raw, filename=filename, store=store
    )
    return ReidentifyResult(
        rows=rows,
        matched=len(rows),
        unmatched_pseudonym_ids=unmatched,
        last_response_filename=filename,
        last_response_uploaded_at=uploaded_at,
    )


def _parse_cloud_response(raw: bytes, filename: str) -> list[dict[str, str]]:
    """Accepts either CSV or JSON. JSON may be a list of objects or
    {"results": [...]}. Returns a uniform list of string-valued dicts."""

    # Strict UTF-8 decoding — the cloud-AI contract is JSON or CSV, not
    # arbitrary bytes; silently replacing invalid sequences would mask
    # encoding bugs upstream.
    try:
        text = raw.decode("utf-8").lstrip()
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cloud response is not valid UTF-8: {exc}",
        ) from exc
    if filename.lower().endswith(".json") or text.startswith(("[", "{")):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid JSON: {exc}",
            ) from exc
        if isinstance(data, dict):
            # ``applicants`` mirrors the wrapper key the export endpoint
            # writes, so a cloud AI that echoes the request structure
            # round-trips without hand-renaming the field.
            data = (
                data.get("applicants")
                or data.get("results")
                or data.get("rows")
                or []
            )
        if not isinstance(data, list):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="JSON must be a list of objects or {results: [...]}.",
            )
        return [{str(k): str(v) for k, v in row.items()} for row in data if isinstance(row, dict)]

    reader = csv.DictReader(io.StringIO(text))
    return [{str(k): str(v) for k, v in row.items() if k is not None} for row in reader]
