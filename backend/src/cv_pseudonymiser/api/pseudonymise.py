"""PDF upload + pseudonymisation pipeline.

Real LLM-driven identifier detection. The detector is a FastAPI dependency
(:func:`get_detector`) so tests can override it without the upload handler
caring whether it talks to a real LLM or the deterministic mock.
"""

from __future__ import annotations

import asyncio
import functools
import io
import json
from collections.abc import AsyncIterator, Callable

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..models import CampaignStatus
from ..models.entity import IdentifierEntity
from ..services import keychain
from ..services.llm_client import (
    LLMClientError,
    LLMConnectionError,
    LLMResponseError,
    OpenAICompatibleClient,
)
from ..services.llm_detect import detect_identifiers_via_llm, load_prompt
from ..services.pdf_extract import (
    EmptyPDFError,
    PDFExtractionError,
    TooManyPagesError,
    extract_text,
    looks_like_pdf,
)
from ..services.pseudonymiser import pseudonymise
from ..services.settings_store import load_settings as _load_settings
from ..services.store import CampaignNotFound, CampaignStore, get_store
from ._deps import require_unlocked

router = APIRouter(
    prefix="/api/campaigns",
    tags=["pseudonymise"],
    dependencies=[Depends(require_unlocked)],
)

_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB safeguard for the prototype
_READ_CHUNK = 64 * 1024


async def _read_capped(upload: UploadFile, *, cap: int) -> bytes | None:
    """Read up to ``cap`` bytes from ``upload``. Return ``None`` if the file
    exceeds the cap.

    Avoids buffering arbitrarily large bodies into memory before the size
    check runs (the prior `await upload.read()` materialised the full file
    first). When the multipart part advertises a Content-Length larger than
    the cap, we refuse without any IO.
    """

    if upload.size is not None and upload.size > cap:
        return None
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_READ_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > cap:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


Detector = Callable[[str], list[IdentifierEntity]]


def get_detector() -> Detector:
    """Default production detector: real LLM via the active profile.

    Tests override this via ``app.dependency_overrides[get_detector]`` so they
    do not need a running Ollama. Network errors at upload time are caught by
    the upload handler and surfaced as per-file skip reasons.
    """

    settings = _load_settings()
    profile = next(
        (p for p in settings.profiles if p.name == settings.active_profile),
        None,
    )
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"Active profile '{settings.active_profile}' is not in the profile list. "
                "Open Settings, pick a profile, and save before uploading."
            ),
        )
    api_key = keychain.get_api_key(profile.name.value)
    client = OpenAICompatibleClient(
        base_url=str(profile.endpoint_url),
        model=profile.model,
        api_key=api_key,
        # Upload-time timeout is generous — gemma4:26b on consumer hardware
        # can take several minutes per CV. The Settings "Test connection"
        # path uses its own short timeout (10 s) and is unaffected.
        timeout=600.0,
    )
    return functools.partial(
        detect_identifiers_via_llm, client=client, system_prompt=load_prompt()
    )


class UploadResult(BaseModel):
    accepted: int
    skipped: list[str]


def _skip_reason(filename: str, reason: str) -> str:
    return f"{filename}: {reason}"


class _FileOutcome(BaseModel):
    """Internal per-file result, shared by the batch and streaming endpoints."""

    filename: str
    status: str  # "accepted" | "skipped"
    reason: str | None = None
    pseudonym_id: int | None = None
    identifier_count: int | None = None


def _process_one_file(
    *,
    filename: str,
    raw: bytes,
    campaign_id: str,
    store: CampaignStore,
    detect: Detector,
) -> _FileOutcome:
    """Run validation → extract → detect → persist for a single file.

    All exceptions for the file's content are caught and turned into
    ``status="skipped"`` outcomes. Errors that are not file-specific
    (CampaignNotFound, programmer bugs) propagate.
    """

    if len(raw) == 0:
        return _FileOutcome(filename=filename, status="skipped", reason="empty file")
    if not looks_like_pdf(raw):
        return _FileOutcome(
            filename=filename,
            status="skipped",
            reason="not a PDF (missing %PDF- signature)",
        )

    try:
        text = extract_text(io.BytesIO(raw))
    except EmptyPDFError as exc:
        return _FileOutcome(
            filename=filename, status="skipped", reason=f"no extractable text — {exc}"
        )
    except TooManyPagesError as exc:
        return _FileOutcome(
            filename=filename, status="skipped", reason=str(exc)
        )
    except PDFExtractionError as exc:
        return _FileOutcome(
            filename=filename, status="skipped", reason=f"could not parse PDF — {exc}"
        )

    try:
        applicant = store.add_applicant_atomic(
            campaign_id,
            lambda assigned_id: pseudonymise(
                text,
                applicant_id=assigned_id,
                source_filename=filename,
                detect=detect,
            ),
        )
    except LLMConnectionError as exc:
        return _FileOutcome(
            filename=filename, status="skipped", reason=f"LLM unreachable — {exc}"
        )
    except LLMResponseError as exc:
        return _FileOutcome(
            filename=filename, status="skipped", reason=f"LLM bad response — {exc}"
        )
    except LLMClientError as exc:
        return _FileOutcome(filename=filename, status="skipped", reason=f"LLM error — {exc}")

    return _FileOutcome(
        filename=filename,
        status="accepted",
        pseudonym_id=applicant.pseudonym_id,
        identifier_count=len(applicant.identifiers),
    )


@router.post("/{campaign_id}/upload", response_model=UploadResult)
async def upload_pdfs(
    campaign_id: str,
    files: list[UploadFile] = File(...),
    store: CampaignStore = Depends(get_store),
    detect: Detector = Depends(get_detector),
) -> UploadResult:
    """Batch upload — single response after all files finish.

    Kept for tests and scripted usage. Browsers should prefer
    ``upload-stream`` so the user sees per-file progress.
    """

    try:
        store.get(campaign_id)
    except CampaignNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    accepted = 0
    skipped: list[str] = []
    for upload in files:
        filename = upload.filename or "unnamed.pdf"
        raw = await _read_capped(upload, cap=_MAX_UPLOAD_BYTES)
        if raw is None:
            skipped.append(
                _skip_reason(filename, f"exceeds {_MAX_UPLOAD_BYTES} bytes")
            )
            continue
        outcome = _process_one_file(
            filename=filename,
            raw=raw,
            campaign_id=campaign_id,
            store=store,
            detect=detect,
        )
        if outcome.status == "accepted":
            accepted += 1
        else:
            skipped.append(_skip_reason(outcome.filename, outcome.reason or "unknown"))

    if accepted > 0:
        store.mark_status(campaign_id, CampaignStatus.PSEUDONYMISED)
    return UploadResult(accepted=accepted, skipped=skipped)


def _sse(payload: dict) -> bytes:
    """Format a payload as an SSE ``data:`` frame."""

    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


@router.post("/{campaign_id}/upload-stream")
async def upload_pdfs_stream(
    campaign_id: str,
    files: list[UploadFile] = File(...),
    store: CampaignStore = Depends(get_store),
    detect: Detector = Depends(get_detector),
) -> StreamingResponse:
    """Streaming upload — emits one Server-Sent Event per file as it finishes.

    Event payloads (all ``data:`` lines are JSON):
      * ``{"event":"start","total":N}`` once at the beginning.
      * ``{"event":"file_start","index":i,"filename":"X"}`` before each file.
      * ``{"event":"file_done","index":i,"filename":"X","status":"accepted",
            "pseudonym_id":n,"identifier_count":m}`` on success.
      * ``{"event":"file_done","index":i,"filename":"X","status":"skipped",
            "reason":"..."}`` on per-file failure.
      * ``{"event":"done","accepted":N,"skipped":[...]}`` once at the end.

    The PDF + LLM call for each file runs in a worker thread
    (:func:`asyncio.to_thread`) so that yielding the SSE frame happens on the
    event loop without blocking it.
    """

    try:
        store.get(campaign_id)
    except CampaignNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    # Drain the multipart body before the streaming response starts — files
    # are already in memory by the time FastAPI hands them to us, but reading
    # them now forces the SpooledTemporaryFile to materialise. ``None`` from
    # ``_read_capped`` means the file exceeded the size cap; we keep the entry
    # so the SSE stream still emits one ``file_done`` per uploaded part.
    queued: list[tuple[str, bytes | None]] = []
    for upload in files:
        filename = upload.filename or "unnamed.pdf"
        raw = await _read_capped(upload, cap=_MAX_UPLOAD_BYTES)
        queued.append((filename, raw))

    async def event_stream() -> AsyncIterator[bytes]:
        accepted = 0
        skipped: list[str] = []

        yield _sse({"event": "start", "total": len(queued)})

        for index, (filename, raw) in enumerate(queued):
            yield _sse({"event": "file_start", "index": index, "filename": filename})

            if raw is None:
                outcome = _FileOutcome(
                    filename=filename,
                    status="skipped",
                    reason=f"exceeds {_MAX_UPLOAD_BYTES} bytes",
                )
            else:
                outcome = await asyncio.to_thread(
                    _process_one_file,
                    filename=filename,
                    raw=raw,
                    campaign_id=campaign_id,
                    store=store,
                    detect=detect,
                )

            if outcome.status == "accepted":
                accepted += 1
                yield _sse(
                    {
                        "event": "file_done",
                        "index": index,
                        "filename": outcome.filename,
                        "status": "accepted",
                        "pseudonym_id": outcome.pseudonym_id,
                        "identifier_count": outcome.identifier_count,
                    }
                )
            else:
                skipped.append(_skip_reason(outcome.filename, outcome.reason or "unknown"))
                yield _sse(
                    {
                        "event": "file_done",
                        "index": index,
                        "filename": outcome.filename,
                        "status": "skipped",
                        "reason": outcome.reason,
                    }
                )

        if accepted > 0:
            await asyncio.to_thread(store.mark_status, campaign_id, CampaignStatus.PSEUDONYMISED)

        yield _sse({"event": "done", "accepted": accepted, "skipped": skipped})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            # Disable proxy buffering so each SSE frame reaches the browser
            # immediately. Vite's dev proxy already streams; the header is
            # there for any production reverse-proxy (e.g. nginx).
            "X-Accel-Buffering": "no",
        },
    )


