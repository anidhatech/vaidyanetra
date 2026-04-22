"""
Summarisation API endpoints.

Provides endpoints for summarising uploaded documents and raw text,
querying task status, and retrieving cached summary results.

All endpoints are prefixed with ``/api/v1/summarise`` and require
a valid JWT bearer token.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    Request,
    status,
)

from vaidyanetra.common.auth import get_current_user, require_permission, Permission
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.common.utils.redis import RedisClient, get_redis
from vaidyanetra.common.utils.storage import MinIOStorage, get_storage
from vaidyanetra.services.summariser.config import (
    SummariserSettings,
    get_summariser_settings,
)
from vaidyanetra.services.summariser.schemas import (
    SummariseDocumentResponse,
    SummariseRequest,
    SummariseResponse,
    SummariseTextRequest,
    SummariseTextResponse,
    SummaryMode,
    SummaryResult,
    TaskState,
    TaskStatus,
)
from vaidyanetra.services.summariser.services.summariser import (
    SummarisationConfig,
    summarise_text,
)
from vaidyanetra.services.summariser.services.processor import (
    get_summary_result,
    get_task_status,
    process_document,
)
from vaidyanetra.services.summariser.services.ml_summariser import (
    MLSummarisationConfig,
    summarise_document,
)

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1/summarise",
    tags=["summarise"],
)


# ── Dependency shortcuts ────────────────────────────────────────────


async def _get_settings() -> SummariserSettings:
    """FastAPI dependency returning summariser settings."""
    return get_summariser_settings()


async def _get_redis_client() -> RedisClient:
    """FastAPI dependency returning a connected Redis client."""
    return await get_redis()


async def _get_minio_storage() -> MinIOStorage:
    """FastAPI dependency returning the MinIO storage singleton."""
    return get_storage()


# ── POST /api/v1/summarise/text ─────────────────────────────────────


@router.post(
    "/text",
    response_model=SummariseTextResponse,
    status_code=status.HTTP_200_OK,
    summary="Summarise raw text",
    description=(
        "Accept a JSON body containing raw text and return a structured "
        "summary with optional metadata extraction (key findings, "
        "recommendations, regulatory references, dates/deadlines)."
    ),
)
async def summarise_text_endpoint(
    body: SummariseTextRequest,
    request: Request,
    current_user=Depends(require_permission(Permission.SUMMARISE_RUN)),
    settings: SummariserSettings = Depends(_get_settings),
) -> SummariseTextResponse:
    """
    Synchronously summarise the provided raw text.

    The request body must include the ``text`` field. Optionally specify
    ``num_sentences`` to control summary length, ``mode`` to select the
    summarisation algorithm, ``language`` for the input language, and
    ``extract_metadata`` to control structured extraction.

    Args:
        body: Validated request body.
        request: Starlette request (used for request-ID propagation).
        current_user: Authenticated user from JWT middleware.
        settings: Summariser configuration.

    Returns:
        A :class:`SummariseTextResponse` with the structured summary
        result.

    Raises:
        HTTPException 400: If the input text exceeds the configured
            maximum length.
        HTTPException 400: If the requested language is not supported.
    """
    request_id = getattr(request.state, "request_id", None)
    logger.info(
        "summarise_text_request",
        request_id=request_id,
        text_length=len(body.text),
        mode=body.mode.value,
        language=body.language,
    )

    # Validate input length against configured maximum
    if len(body.text) > settings.SUMMARISER_MAX_INPUT_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Input text length ({len(body.text)} characters) exceeds "
                f"the maximum allowed length of "
                f"{settings.SUMMARISER_MAX_INPUT_LENGTH} characters."
            ),
        )

    # Validate language support
    if body.language not in settings.supported_language_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported language: '{body.language}'. "
                f"Supported languages: "
                f"{', '.join(settings.supported_language_list)}."
            ),
        )

    # Determine number of sentences
    num_sentences = (
        body.num_sentences
        if body.num_sentences is not None
        else settings.SUMMARISER_DEFAULT_SUMMARY_LENGTH
    )

    config = SummarisationConfig(
        num_sentences=num_sentences,
        extract_metadata=body.extract_metadata,
    )

    result = summarise_text(body.text, config=config)

    logger.info(
        "summarise_text_complete",
        request_id=request_id,
        sentence_count=result.sentence_count,
        compression_ratio=result.compression_ratio,
        processing_time_ms=result.processing_time_ms,
    )

    return SummariseTextResponse(
        result=result,
        request_id=request_id,
    )


# ── POST /api/v1/summarise (unified ML pipeline) ─────────────────────


@router.post(
    "",
    response_model=SummariseResponse,
    status_code=status.HTTP_200_OK,
    summary="Summarise a long regulatory document",
    description=(
        "Summarise a long regulatory document (10K+ tokens) using "
        "BigBird-PEGASUS with optional LLaMA 3 refinement. Returns a "
        "consolidated summary, key insights, confidence score, "
        "section-wise summaries, and factual consistency assessment."
    ),
)
async def summarise_endpoint(
    body: SummariseRequest,
    request: Request,
    current_user=Depends(require_permission(Permission.SUMMARISE_RUN)),
    settings: SummariserSettings = Depends(_get_settings),
) -> SummariseResponse:
    """
    Unified summarisation endpoint for long regulatory documents.

    Supports multiple modes:
    - ``bigbird``: BigBird-PEGASUS abstractive summarisation with chunking.
    - ``bigbird_llama``: BigBird-PEGASUS + LLaMA 3 refinement.
    - ``extractive``: Falls back to TF-IDF extractive summarisation.

    Args:
        body: Validated request body with document text and options.
        request: Starlette request (for request-ID propagation).
        current_user: Authenticated user from JWT middleware.
        settings: Summariser configuration.

    Returns:
        A :class:`SummariseResponse` with summary, key insights,
        confidence score, section summaries, and consistency assessment.
    """
    request_id = getattr(request.state, "request_id", None)
    logger.info(
        "summarise_request",
        request_id=request_id,
        text_length=len(body.text),
        mode=body.mode.value,
    )

    # Validate input length
    if len(body.text) > settings.SUMMARISER_MAX_INPUT_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Input text length ({len(body.text)} characters) exceeds "
                f"the maximum allowed length of "
                f"{settings.SUMMARISER_MAX_INPUT_LENGTH} characters."
            ),
        )

    # Validate language
    if body.language not in settings.supported_language_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported language: '{body.language}'. "
                f"Supported: {', '.join(settings.supported_language_list)}."
            ),
        )

    # Route to appropriate pipeline
    if body.mode in (SummaryMode.BIGBIRD, SummaryMode.BIGBIRD_LLAMA):
        use_llama = (
            body.mode == SummaryMode.BIGBIRD_LLAMA
            or body.refine_with_llama
        )

        ml_config = MLSummarisationConfig(
            max_chunk_tokens=settings.SUMMARISER_BIGBIRD_MAX_INPUT_TOKENS,
            chunk_overlap_tokens=settings.SUMMARISER_CHUNK_OVERLAP_TOKENS,
            max_output_tokens=settings.SUMMARISER_BIGBIRD_MAX_OUTPUT_TOKENS,
            num_beams=settings.SUMMARISER_BIGBIRD_NUM_BEAMS,
            length_penalty=settings.SUMMARISER_BIGBIRD_LENGTH_PENALTY,
            include_section_summaries=body.include_section_summaries,
            refine_with_llama=use_llama,
            llama_max_new_tokens=settings.SUMMARISER_LLAMA_MAX_NEW_TOKENS,
            llama_temperature=settings.SUMMARISER_LLAMA_TEMPERATURE,
            check_consistency=settings.SUMMARISER_CONSISTENCY_CHECK_ENABLED,
            extract_metadata=body.extract_metadata,
        )

        result = summarise_document(body.text, config=ml_config)
        result.request_id = request_id

        logger.info(
            "summarise_complete",
            request_id=request_id,
            mode=result.metadata.get("mode_used"),
            num_chunks=result.metadata.get("num_chunks"),
            confidence=result.confidence_score,
            processing_time_ms=result.metadata.get("processing_time_ms"),
        )

        return result

    # Fallback: extractive mode wrapped in SummariseResponse
    from vaidyanetra.services.summariser.services.summariser import (
        extract_key_findings as _extract_findings,
        tokenise_sentences as _tokenise,
    )
    import time as _time

    _start = _time.perf_counter()
    num_sentences = body.max_summary_length or settings.SUMMARISER_DEFAULT_SUMMARY_LENGTH
    config = SummarisationConfig(
        num_sentences=min(num_sentences, 100),
        extract_metadata=body.extract_metadata,
    )
    ext_result = summarise_text(body.text, config=config)
    _elapsed = (_time.perf_counter() - _start) * 1000

    # Build key insights from extractive result
    insights = ext_result.key_findings[:5]
    if not insights:
        sentences = _tokenise(ext_result.summary_text)
        insights = sentences[:3]

    return SummariseResponse(
        summary=ext_result.summary_text,
        key_insights=insights,
        confidence_score=round(
            min(1.0 - ext_result.compression_ratio, 0.95), 4
        ),
        section_summaries=[],
        consistency=None,
        metadata={
            "mode_used": "extractive",
            "num_chunks": 1,
            "original_length_chars": len(body.text),
            "original_word_count": ext_result.original_word_count,
            "summary_word_count": ext_result.word_count,
            "compression_ratio": ext_result.compression_ratio,
            "processing_time_ms": round(_elapsed, 2),
            "llama_refined": False,
        },
        request_id=request_id,
    )


# ── POST /api/v1/summarise/document/{document_id} ───────────────────


@router.post(
    "/document/{document_id}",
    response_model=SummariseDocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Summarise a document asynchronously",
    description=(
        "Queue a previously uploaded document for asynchronous "
        "summarisation and return a task ID for polling."
    ),
)
async def summarise_document_endpoint(
    document_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    num_sentences: Optional[int] = Query(
        default=None,
        ge=1,
        le=100,
        description=(
            "Number of sentences in the summary. Uses service default "
            "when not specified."
        ),
    ),
    mode: SummaryMode = Query(
        default=SummaryMode.EXTRACTIVE,
        description="Summarisation algorithm to use.",
    ),
    language: str = Query(
        default="en",
        min_length=2,
        max_length=5,
        description="ISO 639-1 language code of the document.",
    ),
    extract_metadata: bool = Query(
        default=True,
        description="Extract structured metadata from the document.",
    ),
    current_user=Depends(require_permission(Permission.SUMMARISE_RUN)),
    settings: SummariserSettings = Depends(_get_settings),
    redis: RedisClient = Depends(_get_redis_client),
    storage: MinIOStorage = Depends(_get_minio_storage),
) -> SummariseDocumentResponse:
    """
    Queue a document for asynchronous summarisation.

    The document must have been previously uploaded to MinIO with the
    given ``document_id``. Processing happens in a background task;
    the endpoint returns immediately with a task ID that can be polled
    via ``GET /api/v1/summarise/status/{task_id}``.

    Args:
        document_id: Identifier of the document in MinIO storage.
        background_tasks: FastAPI background task runner.
        request: Starlette request.
        num_sentences: Optional number of sentences for the summary.
        mode: Summarisation algorithm to use.
        language: ISO 639-1 language code of the document.
        extract_metadata: Whether to extract structured metadata.
        current_user: Authenticated user.
        settings: Summariser configuration.
        redis: Redis client for task state.
        storage: MinIO storage for document retrieval.

    Returns:
        A :class:`SummariseDocumentResponse` containing the task and
        document identifiers.

    Raises:
        HTTPException 400: If the requested language is not supported.
    """
    # Validate language support
    if language not in settings.supported_language_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported language: '{language}'. "
                f"Supported languages: "
                f"{', '.join(settings.supported_language_list)}."
            ),
        )

    # Determine number of sentences
    resolved_num_sentences = (
        num_sentences
        if num_sentences is not None
        else settings.SUMMARISER_DEFAULT_SUMMARY_LENGTH
    )

    # Generate task identifier
    task_id = f"task-{uuid.uuid4()}"
    created_at = datetime.utcnow()

    # Persist initial task state
    initial_status = TaskStatus(
        task_id=task_id,
        document_id=document_id,
        status=TaskState.PENDING,
        progress_percent=0,
        message="Document accepted for summarisation.",
        created_at=created_at,
    )
    await redis.set(
        f"summariser:task:{task_id}",
        initial_status.model_dump(mode="json"),
        ttl=7 * 24 * 3600,
    )

    logger.info(
        "document_summarise_accepted",
        task_id=task_id,
        document_id=document_id,
        num_sentences=resolved_num_sentences,
        mode=mode.value,
        language=language,
    )

    # Schedule background processing
    background_tasks.add_task(
        process_document,
        document_id=document_id,
        task_id=task_id,
        redis=redis,
        storage=storage,
        minio_bucket=settings.SUMMARISER_MINIO_PREFIX,
        num_sentences=resolved_num_sentences,
        extract_metadata=extract_metadata,
        cache_ttl=settings.SUMMARISER_CACHE_TTL_SECONDS,
    )

    return SummariseDocumentResponse(
        task_id=task_id,
        document_id=document_id,
        status=TaskState.PENDING,
        message="Document accepted for summarisation.",
        created_at=created_at,
    )


# ── GET /api/v1/summarise/status/{task_id} ──────────────────────────


@router.get(
    "/status/{task_id}",
    response_model=TaskStatus,
    summary="Get summarisation task status",
    description="Poll the current status of a summarisation task.",
)
async def get_task_status_endpoint(
    task_id: str,
    current_user=Depends(require_permission(Permission.SUMMARISE_READ)),
    redis: RedisClient = Depends(_get_redis_client),
) -> TaskStatus:
    """
    Retrieve the current status of a summarisation task.

    Args:
        task_id: Unique task identifier returned by the document
            summarisation endpoint.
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


# ── GET /api/v1/summarise/result/{task_id} ──────────────────────────


@router.get(
    "/result/{task_id}",
    response_model=SummaryResult,
    summary="Get cached summary result",
    description=(
        "Retrieve the cached summary result for a completed "
        "summarisation task."
    ),
)
async def get_result_endpoint(
    task_id: str,
    current_user=Depends(require_permission(Permission.SUMMARISE_READ)),
    redis: RedisClient = Depends(_get_redis_client),
) -> SummaryResult:
    """
    Retrieve the cached summary result for a completed task.

    The result is only available after the associated task reaches
    the ``completed`` state and remains cached for the configured TTL.

    Args:
        task_id: Unique task identifier.
        current_user: Authenticated user.
        redis: Redis client.

    Returns:
        The :class:`SummaryResult` for the task.

    Raises:
        HTTPException 404: If no result exists for the task ID.
    """
    result = await get_summary_result(redis, task_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No summary result found for task '{task_id}'. "
                "The task may still be processing, the result may have "
                "expired, or the task ID is invalid."
            ),
        )
    return result
