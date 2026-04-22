"""
Anonymisation API endpoints.

Provides endpoints for anonymising uploaded documents and raw text,
querying task status, and retrieving de-identification reports.

All endpoints are prefixed with ``/api/v1/anonymise`` and require
a valid JWT bearer token.

Endpoints
---------
* ``POST /api/v1/anonymise/text`` -- Synchronous text anonymisation.
* ``POST /api/v1/anonymise/document`` -- Async document upload
  (PDF, DOCX, plain text).
* ``GET /api/v1/anonymise/status/{task_id}`` -- Poll task status.
* ``GET /api/v1/anonymise/report/{document_id}`` -- Retrieve
  de-identification report.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)

from vaidyanetra.common.auth import get_current_user, require_permission, Permission
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.common.utils.redis import RedisClient, get_redis
from vaidyanetra.common.utils.storage import MinIOStorage, get_storage
from vaidyanetra.services.anonymiser.config import (
    AnonymiserSettings,
    get_anonymiser_settings,
)
from vaidyanetra.services.anonymiser.schemas import (
    AnonymisationMode,
    AnonymiseDocumentResponse,
    AnonymiseTextRequest,
    AnonymiseTextResponse,
    DetectionStrategy,
    RedactionReport,
    RedactionType,
    TaskState,
    TaskStatus,
)
from vaidyanetra.services.anonymiser.services.processor import (
    get_redaction_report,
    get_task_status,
    process_document,
)

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1/anonymise",
    tags=["anonymise"],
)


# ── Dependency shortcuts ────────────────────────────────────────────


async def _get_settings() -> AnonymiserSettings:
    """FastAPI dependency returning anonymiser settings."""
    return get_anonymiser_settings()


async def _get_redis_client() -> RedisClient:
    """FastAPI dependency returning a connected Redis client."""
    return await get_redis()


async def _get_minio_storage() -> MinIOStorage:
    """FastAPI dependency returning the MinIO storage singleton."""
    return get_storage()


# ── POST /api/v1/anonymise/text ─────────────────────────────────────


@router.post(
    "/text",
    response_model=AnonymiseTextResponse,
    status_code=status.HTTP_200_OK,
    summary="Anonymise raw text",
    description=(
        "Accept a JSON body containing raw text and return the text "
        "with all detected PII/PHI replaced by redaction tokens or "
        "pseudonyms.  Supports hybrid detection (regex + ClinicalBERT NER)."
    ),
)
async def anonymise_text_endpoint(
    body: AnonymiseTextRequest,
    request: Request,
    current_user=Depends(require_permission(Permission.ANONYMISE_RUN)),
) -> AnonymiseTextResponse:
    """
    Synchronously anonymise the provided raw text.

    The request body must include the ``text`` field.  Optionally specify:

    * ``redaction_types`` to limit which PII categories are detected.
    * ``mode`` to choose between redaction and pseudonymisation.
    * ``strategy`` to select detection engines (hybrid, regex_only, ner_only).
    * ``include_report`` to control detailed report generation.

    Args:
        body: Validated request body.
        request: Starlette request (used for request-ID propagation).
        current_user: Authenticated user from JWT middleware.

    Returns:
        An :class:`AnonymiseTextResponse` with the anonymised text
        and an optional redaction report.
    """
    request_id = getattr(request.state, "request_id", None)
    logger.info(
        "anonymise_text_request",
        request_id=request_id,
        text_length=len(body.text),
        mode=body.mode.value,
        strategy=body.strategy.value,
        redaction_types=(
            [r.value for r in body.redaction_types]
            if body.redaction_types else "all"
        ),
    )

    # Get the anonymisation service from app state
    service = request.app.state.anonymisation_service

    result = await service.anonymise(
        body.text,
        mode=body.mode,
        strategy=body.strategy,
        redaction_types=body.redaction_types,
        include_report=body.include_report,
    )

    logger.info(
        "anonymise_text_complete",
        request_id=request_id,
        total_redactions=result.report.total_redactions,
        processing_time_ms=result.report.processing_time_ms,
        regex_detections=result.report.regex_detections,
        ner_detections=result.report.ner_detections,
        boosted_detections=result.report.boosted_detections,
    )

    return AnonymiseTextResponse(
        anonymised_text=result.anonymised_text,
        report=result.report if body.include_report else None,
        request_id=request_id,
    )


# ── POST /api/v1/anonymise/document ─────────────────────────────────


@router.post(
    "/document",
    response_model=AnonymiseDocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and anonymise a document",
    description=(
        "Accept a file upload (PDF, DOCX, or plain text), queue it "
        "for asynchronous anonymisation, and return a task ID for polling.  "
        "Supports ClinicalBERT NER and pseudonymisation."
    ),
)
async def anonymise_document_endpoint(
    background_tasks: BackgroundTasks,
    request: Request,
    file: UploadFile = File(..., description="Document file to anonymise."),
    redaction_types: Optional[str] = Query(
        default=None,
        description=(
            "Comma-separated list of PII types to redact "
            "(e.g. 'AADHAAR,PAN,PHONE'). Omit to redact all."
        ),
    ),
    mode: str = Query(
        default="redact",
        description="Anonymisation mode: 'redact' or 'pseudonymise'.",
    ),
    strategy: str = Query(
        default="hybrid",
        description="Detection strategy: 'hybrid', 'regex_only', or 'ner_only'.",
    ),
    current_user=Depends(require_permission(Permission.ANONYMISE_RUN)),
    settings: AnonymiserSettings = Depends(_get_settings),
    redis: RedisClient = Depends(_get_redis_client),
    storage: MinIOStorage = Depends(_get_minio_storage),
) -> AnonymiseDocumentResponse:
    """
    Upload a document for asynchronous anonymisation.

    The file is validated against the configured maximum size and
    supported MIME types.  Processing happens in a background task;
    the endpoint returns immediately with a task ID that can be polled
    via ``GET /api/v1/anonymise/status/{task_id}``.

    Args:
        background_tasks: FastAPI background task runner.
        request: Starlette request.
        file: Uploaded file.
        redaction_types: Optional comma-separated PII types to redact.
        mode: Anonymisation mode (redact or pseudonymise).
        strategy: Detection strategy (hybrid, regex_only, ner_only).
        current_user: Authenticated user.
        settings: Anonymiser configuration.
        redis: Redis client for task state.
        storage: MinIO storage for document persistence.

    Returns:
        An :class:`AnonymiseDocumentResponse` containing the task and
        document identifiers.

    Raises:
        HTTPException 413: If the file exceeds the maximum size.
        HTTPException 415: If the file type is not supported.
        HTTPException 400: If the file is empty or unreadable.
    """
    # Validate content type
    content_type = file.content_type or "application/octet-stream"

    # Try to detect from filename if content type is generic
    if content_type == "application/octet-stream" and file.filename:
        from vaidyanetra.services.anonymiser.services.document_handler import (
            detect_content_type,
        )
        detected = detect_content_type(file.filename)
        if detected:
            content_type = detected

    if content_type not in settings.supported_format_list:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type: '{content_type}'. "
                f"Accepted types: {', '.join(settings.supported_format_list)}."
            ),
        )

    # Read file content
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # Validate file size
    if len(file_bytes) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File size ({len(file_bytes)} bytes) exceeds the maximum "
                f"allowed size of {settings.ANONYMISER_MAX_FILE_SIZE_MB} MB."
            ),
        )

    # Parse optional redaction types
    parsed_types: Optional[list[RedactionType]] = None
    if redaction_types:
        try:
            parsed_types = [
                RedactionType(t.strip().upper())
                for t in redaction_types.split(",")
                if t.strip()
            ]
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid redaction type: {exc}",
            )

    # Validate mode and strategy
    try:
        parsed_mode = AnonymisationMode(mode.lower())
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid mode '{mode}'. Must be 'redact' or 'pseudonymise'.",
        )

    try:
        parsed_strategy = DetectionStrategy(strategy.lower())
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid strategy '{strategy}'. "
                "Must be 'hybrid', 'regex_only', or 'ner_only'."
            ),
        )

    # Generate identifiers
    task_id = f"task-{uuid.uuid4()}"
    document_id = f"doc-{uuid.uuid4()}"
    filename = file.filename or "unnamed"
    created_at = datetime.utcnow()

    # Persist initial task state
    initial_status = TaskStatus(
        task_id=task_id,
        document_id=document_id,
        status=TaskState.PENDING,
        progress_percent=0,
        message="Document accepted for anonymisation.",
        created_at=created_at,
    )
    await redis.set(
        f"anonymiser:task:{task_id}",
        initial_status.model_dump(mode="json"),
        ttl=7 * 24 * 3600,
    )

    logger.info(
        "document_upload_accepted",
        task_id=task_id,
        document_id=document_id,
        filename=filename,
        content_type=content_type,
        file_size=len(file_bytes),
        mode=parsed_mode.value,
        strategy=parsed_strategy.value,
    )

    # Get the anonymisation service from app state
    service = request.app.state.anonymisation_service

    # Schedule background processing
    background_tasks.add_task(
        process_document,
        file_bytes=file_bytes,
        filename=filename,
        content_type=content_type,
        task_id=task_id,
        document_id=document_id,
        redis=redis,
        storage=storage,
        minio_prefix=settings.ANONYMISER_MINIO_PREFIX,
        anonymisation_service=service,
        redaction_types=parsed_types,
        mode=parsed_mode,
        strategy=parsed_strategy,
    )

    return AnonymiseDocumentResponse(
        task_id=task_id,
        document_id=document_id,
        filename=filename,
        content_type=content_type,
        file_size_bytes=len(file_bytes),
        status=TaskState.PENDING,
        message="Document accepted for anonymisation.",
        created_at=created_at,
    )


# ── GET /api/v1/anonymise/status/{task_id} ──────────────────────────


@router.get(
    "/status/{task_id}",
    response_model=TaskStatus,
    summary="Get anonymisation task status",
    description="Poll the current status of an anonymisation task.",
)
async def get_task_status_endpoint(
    task_id: str,
    current_user=Depends(require_permission(Permission.ANONYMISE_READ)),
    redis: RedisClient = Depends(_get_redis_client),
) -> TaskStatus:
    """
    Retrieve the current status of an anonymisation task.

    Args:
        task_id: Unique task identifier returned by the document
            upload endpoint.
        current_user: Authenticated user.
        redis: Redis client.

    Returns:
        The current :class:`TaskStatus`.

    Raises:
        HTTPException 404: If the task ID is not found.
    """
    task = await get_task_status(redis, task_id)
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found.",
        )
    return task


# ── GET /api/v1/anonymise/report/{document_id} ─────────────────────


@router.get(
    "/report/{document_id}",
    response_model=RedactionReport,
    summary="Get de-identification report",
    description=(
        "Retrieve the detailed redaction report for an anonymised "
        "document, including every redacted entity and its position."
    ),
)
async def get_report_endpoint(
    document_id: str,
    current_user=Depends(require_permission(Permission.ANONYMISE_READ)),
    redis: RedisClient = Depends(_get_redis_client),
) -> RedactionReport:
    """
    Retrieve the de-identification report for a processed document.

    The report is only available after the associated task reaches
    the ``completed`` state.

    Args:
        document_id: Unique document identifier.
        current_user: Authenticated user.
        redis: Redis client.

    Returns:
        The :class:`RedactionReport` for the document.

    Raises:
        HTTPException 404: If no report exists for the document ID.
    """
    report = await get_redaction_report(redis, document_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No redaction report found for document '{document_id}'. "
                "The document may still be processing or the ID is invalid."
            ),
        )
    return report
