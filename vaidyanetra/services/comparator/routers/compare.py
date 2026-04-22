"""
Comparison API endpoints.

Provides endpoints for comparing uploaded documents and raw text,
querying task status, and retrieving comparison reports.

All endpoints are prefixed with ``/api/v1/compare`` and require
a valid JWT bearer token.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Request,
    status,
)

from vaidyanetra.common.auth import get_current_user, require_permission, Permission
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.common.utils.redis import RedisClient, get_redis
from vaidyanetra.common.utils.storage import MinIOStorage, get_storage
from vaidyanetra.services.comparator.config import (
    ComparatorSettings,
    get_comparator_settings,
)
from vaidyanetra.services.comparator.schemas import (
    CompareDocumentsRequest,
    CompareDocumentsResponse,
    CompareTextRequest,
    CompareTextResponse,
    ComparisonReport,
    DeepCompareRequest,
    DeepCompareResponse,
    TaskState,
    TaskStatus,
)
from vaidyanetra.services.comparator.services.comparator import compare_texts
from vaidyanetra.services.comparator.services.processor import (
    get_comparison_report,
    get_task_status,
    process_documents,
)
from vaidyanetra.services.comparator.services.ml_comparator import (
    DeepCompareConfig,
    deep_compare,
)

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1/compare",
    tags=["compare"],
)


# -- Dependency shortcuts ----------------------------------------------------


async def _get_settings() -> ComparatorSettings:
    """FastAPI dependency returning comparator settings."""
    return get_comparator_settings()


async def _get_redis_client() -> RedisClient:
    """FastAPI dependency returning a connected Redis client."""
    return await get_redis()


async def _get_minio_storage() -> MinIOStorage:
    """FastAPI dependency returning the MinIO storage singleton."""
    return get_storage()


# -- POST /api/v1/compare/text ----------------------------------------------


@router.post(
    "/text",
    response_model=CompareTextResponse,
    status_code=status.HTTP_200_OK,
    summary="Compare raw text",
    description=(
        "Accept a JSON body containing two text blocks and return a "
        "structured diff report highlighting additions, deletions, "
        "and modifications between them."
    ),
)
async def compare_text_endpoint(
    body: CompareTextRequest,
    request: Request,
    current_user=Depends(require_permission(Permission.COMPARE_RUN)),
    settings: ComparatorSettings = Depends(_get_settings),
) -> CompareTextResponse:
    """
    Synchronously compare two text blocks.

    The request body must include ``source_text`` and ``target_text``.
    Optionally specify ``context_lines`` to control how many unchanged
    lines surround each change in the output.

    Args:
        body: Validated request body.
        request: Starlette request (used for request-ID propagation).
        current_user: Authenticated user from JWT middleware.
        settings: Comparator configuration.

    Returns:
        A :class:`CompareTextResponse` with the full comparison report.
    """
    request_id = getattr(request.state, "request_id", None)
    ctx_lines = (
        body.context_lines
        if body.context_lines is not None
        else settings.COMPARATOR_CONTEXT_LINES
    )

    logger.info(
        "compare_text_request",
        request_id=request_id,
        source_length=len(body.source_text),
        target_length=len(body.target_text),
        context_lines=ctx_lines,
    )

    report = compare_texts(
        source=body.source_text,
        target=body.target_text,
        context_lines=ctx_lines,
        similarity_threshold=settings.COMPARATOR_SIMILARITY_THRESHOLD,
    )

    logger.info(
        "compare_text_complete",
        request_id=request_id,
        total_changes=report.total_changes,
        similarity_score=report.similarity_score,
        processing_time_ms=report.processing_time_ms,
    )

    return CompareTextResponse(
        report=report,
        request_id=request_id,
    )


# -- POST /api/v1/compare/deep ----------------------------------------------


@router.post(
    "/deep",
    response_model=DeepCompareResponse,
    status_code=status.HTTP_200_OK,
    summary="Deep ML-powered document comparison",
    description=(
        "Compare two document texts using sentence embeddings for semantic "
        "alignment, cross-encoder for high-accuracy similarity on critical "
        "sections, token-level Levenshtein diff, and change significance "
        "scoring. Returns structured diff JSON with highlighted changes."
    ),
)
async def deep_compare_endpoint(
    body: DeepCompareRequest,
    request: Request,
    current_user=Depends(require_permission(Permission.COMPARE_RUN)),
    settings: ComparatorSettings = Depends(_get_settings),
) -> DeepCompareResponse:
    """
    ML-powered deep document comparison.

    Uses Sentence Transformers (MPNet/MiniLM) for semantic sentence
    alignment, a cross-encoder for high-accuracy similarity scoring
    on critical sections, token-level Levenshtein diff for modified
    sentences, and multi-factor significance scoring.

    Args:
        body: Validated request body with source and target texts.
        request: Starlette request (for request-ID).
        current_user: Authenticated user from JWT middleware.
        settings: Comparator configuration.

    Returns:
        A :class:`DeepCompareResponse` with sentence alignments,
        section diffs, highlighted text, and significance scores.
    """
    request_id = getattr(request.state, "request_id", None)

    logger.info(
        "deep_compare_request",
        request_id=request_id,
        source_length=len(body.source_text),
        target_length=len(body.target_text),
        cross_encoder=body.use_cross_encoder,
        token_diffs=body.compute_token_diffs,
    )

    # Parse significance weights from config
    sig_weights: dict[str, float] | None = None
    try:
        raw = settings.COMPARATOR_SIGNIFICANCE_WEIGHTS
        pairs = [p.strip().split(":") for p in raw.split(",")]
        sig_weights = {k.strip(): float(v.strip()) for k, v in pairs}
    except Exception:
        sig_weights = None

    config = DeepCompareConfig(
        semantic_threshold=settings.COMPARATOR_SEMANTIC_SIMILARITY_THRESHOLD,
        cross_encoder_enabled=(
            body.use_cross_encoder
            and settings.COMPARATOR_CROSS_ENCODER_ENABLED
        ),
        cross_encoder_threshold=settings.COMPARATOR_CROSS_ENCODER_THRESHOLD,
        compute_token_diffs=(
            body.compute_token_diffs
            and settings.COMPARATOR_TOKEN_DIFF_ENABLED
        ),
        context_sentences=body.context_sentences,
        significance_weights=sig_weights,
    )

    result = deep_compare(
        source=body.source_text,
        target=body.target_text,
        config=config,
        source_document_id=body.source_document_id,
        target_document_id=body.target_document_id,
    )
    result.request_id = request_id

    logger.info(
        "deep_compare_complete",
        request_id=request_id,
        total_changes=result.summary.get("total_changes"),
        overall_similarity=result.summary.get("overall_similarity"),
        critical_changes=result.summary.get("critical_changes"),
        processing_time_ms=result.processing_time_ms,
    )

    return result


# -- POST /api/v1/compare/documents -----------------------------------------


@router.post(
    "/documents",
    response_model=CompareDocumentsResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Compare two documents from object storage",
    description=(
        "Accept source and target document IDs referencing files "
        "already stored in MinIO, queue them for asynchronous "
        "comparison, and return a task ID for polling."
    ),
)
async def compare_documents_endpoint(
    body: CompareDocumentsRequest,
    background_tasks: BackgroundTasks,
    request: Request,
    current_user=Depends(require_permission(Permission.COMPARE_RUN)),
    settings: ComparatorSettings = Depends(_get_settings),
    redis: RedisClient = Depends(_get_redis_client),
    storage: MinIOStorage = Depends(_get_minio_storage),
) -> CompareDocumentsResponse:
    """
    Queue two documents for asynchronous comparison.

    The documents are fetched from MinIO by their identifiers.
    Processing happens in a background task; the endpoint returns
    immediately with a task ID that can be polled via
    ``GET /api/v1/compare/status/{task_id}``.

    Args:
        body: Validated request body with document identifiers.
        background_tasks: FastAPI background task runner.
        request: Starlette request.
        current_user: Authenticated user.
        settings: Comparator configuration.
        redis: Redis client for task state.
        storage: MinIO storage for document retrieval.

    Returns:
        A :class:`CompareDocumentsResponse` containing the task and
        document identifiers.
    """
    request_id = getattr(request.state, "request_id", None)
    ctx_lines = (
        body.context_lines
        if body.context_lines is not None
        else settings.COMPARATOR_CONTEXT_LINES
    )

    # Generate identifiers
    task_id = f"task-{uuid.uuid4()}"
    created_at = datetime.utcnow()

    # Persist initial task state
    initial_status = TaskStatus(
        task_id=task_id,
        status=TaskState.PENDING,
        progress_percent=0,
        message="Documents accepted for comparison.",
        created_at=created_at,
    )
    await redis.set(
        f"comparator:task:{task_id}",
        initial_status.model_dump(mode="json"),
        ttl=7 * 24 * 3600,
    )

    logger.info(
        "document_comparison_accepted",
        task_id=task_id,
        request_id=request_id,
        source_document_id=body.source_document_id,
        target_document_id=body.target_document_id,
    )

    # Schedule background processing
    background_tasks.add_task(
        process_documents,
        source_doc_id=body.source_document_id,
        target_doc_id=body.target_document_id,
        task_id=task_id,
        redis=redis,
        storage=storage,
        minio_bucket=settings.COMPARATOR_MINIO_PREFIX,
        context_lines=ctx_lines,
        similarity_threshold=settings.COMPARATOR_SIMILARITY_THRESHOLD,
    )

    return CompareDocumentsResponse(
        task_id=task_id,
        source_document_id=body.source_document_id,
        target_document_id=body.target_document_id,
        status=TaskState.PENDING,
        message="Documents accepted for comparison.",
        created_at=created_at,
    )


# -- GET /api/v1/compare/status/{task_id} -----------------------------------


@router.get(
    "/status/{task_id}",
    response_model=TaskStatus,
    summary="Get comparison task status",
    description="Poll the current status of a comparison task.",
)
async def get_task_status_endpoint(
    task_id: str,
    current_user=Depends(require_permission(Permission.COMPARE_READ)),
    redis: RedisClient = Depends(_get_redis_client),
) -> TaskStatus:
    """
    Retrieve the current status of a comparison task.

    Args:
        task_id: Unique task identifier returned by the document
            comparison endpoint.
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


# -- GET /api/v1/compare/report/{task_id} -----------------------------------


@router.get(
    "/report/{task_id}",
    response_model=ComparisonReport,
    summary="Get comparison report",
    description=(
        "Retrieve the detailed comparison report for a completed "
        "task, including all diff entries and similarity scores."
    ),
)
async def get_report_endpoint(
    task_id: str,
    current_user=Depends(require_permission(Permission.COMPARE_READ)),
    redis: RedisClient = Depends(_get_redis_client),
) -> ComparisonReport:
    """
    Retrieve the comparison report for a completed task.

    The report is only available after the associated task reaches
    the ``completed`` state.

    Args:
        task_id: Unique task identifier.
        current_user: Authenticated user.
        redis: Redis client.

    Returns:
        The :class:`ComparisonReport` for the task.

    Raises:
        HTTPException 404: If no report exists for the task ID.
    """
    report = await get_comparison_report(redis, task_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No comparison report found for task '{task_id}'. "
                "The task may still be processing or the ID is invalid."
            ),
        )
    return report
