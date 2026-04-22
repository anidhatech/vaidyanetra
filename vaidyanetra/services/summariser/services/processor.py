"""
Document processor for the Summariser service.

Handles the end-to-end lifecycle of document summarisation:

1. Fetch the document from MinIO object storage.
2. Extract plain text from the document.
3. Run the summarisation engine.
4. Cache the result in Redis.
5. Persist task state updates throughout the pipeline.

Supported input formats:

* **PDF** -- Text extraction via PyPDF2.
* **Plain text / CSV** -- Read directly as UTF-8.
"""

from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Optional

from PyPDF2 import PdfReader

from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.common.utils.redis import RedisClient
from vaidyanetra.common.utils.storage import MinIOStorage
from vaidyanetra.services.summariser.schemas import (
    SummaryResult,
    TaskState,
    TaskStatus,
)
from vaidyanetra.services.summariser.services.summariser import (
    SummarisationConfig,
    summarise_text,
)
from vaidyanetra.services.summariser.services.ml_summariser import (
    MLSummarisationConfig,
    summarise_document,
)

logger = get_logger(__name__)

# Redis key prefixes for task state and cached results
_TASK_KEY_PREFIX = "summariser:task:"
_RESULT_KEY_PREFIX = "summariser:result:"

# TTL for task state in Redis (7 days)
_TASK_STATE_TTL = 7 * 24 * 3600

# TTL for cached summary results (1 hour default, overridden by config)
_RESULT_CACHE_TTL = 3600


# -- Text extraction --------------------------------------------------------


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract all text content from a PDF file.

    Reads each page sequentially and concatenates the extracted text
    separated by newlines.

    Args:
        file_bytes: Raw PDF file content.

    Returns:
        Concatenated plain-text content of all pages.

    Raises:
        ValueError: If the PDF is encrypted or unreadable.
    """
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to read PDF file: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError(
            "Encrypted PDF files are not supported. Please provide an "
            "unencrypted document."
        )

    pages: list[str] = []
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            pages.append(page_text)
        else:
            logger.warning(
                "pdf_page_no_text",
                page=page_num,
                message="No extractable text on this page.",
            )

    return "\n".join(pages)


def extract_text_from_plain(file_bytes: bytes) -> str:
    """
    Decode raw bytes as UTF-8 plain text.

    Falls back to latin-1 if UTF-8 decoding fails.

    Args:
        file_bytes: Raw file content.

    Returns:
        Decoded text string.
    """
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        logger.warning("text_decode_fallback", encoding="latin-1")
        return file_bytes.decode("latin-1")


def extract_text(file_bytes: bytes, content_type: str) -> str:
    """
    Extract plain text from a file based on its MIME type.

    Args:
        file_bytes: Raw file content.
        content_type: MIME type of the file.

    Returns:
        Extracted plain-text string.

    Raises:
        ValueError: If the content type is not supported.
    """
    if content_type == "application/pdf":
        return extract_text_from_pdf(file_bytes)
    if content_type in ("text/plain", "text/csv"):
        return extract_text_from_plain(file_bytes)
    raise ValueError(
        f"Unsupported content type: '{content_type}'. "
        "Accepted types: application/pdf, text/plain, text/csv."
    )


# -- Task-state helpers -----------------------------------------------------


async def _save_task_state(
    redis: RedisClient,
    task_status: TaskStatus,
) -> None:
    """
    Persist the current task state to Redis.

    Args:
        redis: Connected Redis client.
        task_status: Task status object to persist.
    """
    key = f"{_TASK_KEY_PREFIX}{task_status.task_id}"
    payload = task_status.model_dump(mode="json")
    await redis.set(key, payload, ttl=_TASK_STATE_TTL)


async def get_task_status(
    redis: RedisClient,
    task_id: str,
) -> Optional[TaskStatus]:
    """
    Retrieve task state from Redis.

    Args:
        redis: Connected Redis client.
        task_id: Unique task identifier.

    Returns:
        A :class:`TaskStatus` if the task exists, ``None`` otherwise.
    """
    key = f"{_TASK_KEY_PREFIX}{task_id}"
    data = await redis.get(key)
    if data is None:
        return None
    if isinstance(data, str):
        data = json.loads(data)
    return TaskStatus(**data)


async def save_summary_result(
    redis: RedisClient,
    task_id: str,
    result: SummaryResult,
    ttl: int = _RESULT_CACHE_TTL,
) -> None:
    """
    Cache a summary result in Redis keyed by task ID.

    Args:
        redis: Connected Redis client.
        task_id: Unique task identifier.
        result: The summary result to cache.
        ttl: Cache TTL in seconds.
    """
    key = f"{_RESULT_KEY_PREFIX}{task_id}"
    payload = result.model_dump(mode="json")
    await redis.set(key, payload, ttl=ttl)


async def get_summary_result(
    redis: RedisClient,
    task_id: str,
) -> Optional[SummaryResult]:
    """
    Retrieve a cached summary result from Redis.

    Args:
        redis: Connected Redis client.
        task_id: Unique task identifier.

    Returns:
        A :class:`SummaryResult` if found, ``None`` otherwise.
    """
    key = f"{_RESULT_KEY_PREFIX}{task_id}"
    data = await redis.get(key)
    if data is None:
        return None
    if isinstance(data, str):
        data = json.loads(data)
    return SummaryResult(**data)


# -- Document processing pipeline -------------------------------------------


async def process_document(
    document_id: str,
    task_id: str,
    redis: RedisClient,
    storage: MinIOStorage,
    minio_bucket: str,
    num_sentences: int = 5,
    extract_metadata: bool = True,
    cache_ttl: int = _RESULT_CACHE_TTL,
) -> SummaryResult:
    """
    Execute the full document summarisation pipeline.

    Steps:

    1. Update task state to ``processing``.
    2. Fetch the document from MinIO.
    3. Detect content type and extract text.
    4. Run the summarisation engine.
    5. Cache the result in Redis.
    6. Update task state to ``completed`` (or ``failed`` on error).

    Args:
        document_id: Unique identifier of the document in MinIO.
            Used to locate the object in the configured bucket.
        task_id: Unique task identifier for state tracking.
        redis: Connected Redis client.
        storage: Configured MinIO storage wrapper.
        minio_bucket: MinIO bucket name containing the document.
        num_sentences: Number of sentences for the extractive summary.
        extract_metadata: Whether to extract structured metadata.
        cache_ttl: TTL for the cached summary result in Redis.

    Returns:
        The :class:`SummaryResult` containing the summary and
        extracted metadata.

    Raises:
        ValueError: If text extraction fails.
        Exception: Re-raised after updating task state to ``failed``.
    """
    created_at = datetime.utcnow()

    # Mark task as processing
    task_status = TaskStatus(
        task_id=task_id,
        document_id=document_id,
        status=TaskState.PROCESSING,
        progress_percent=10,
        message="Fetching document from storage.",
        created_at=created_at,
    )
    await _save_task_state(redis, task_status)

    try:
        # Step 1: Fetch document from MinIO
        logger.info(
            "document_fetch_start",
            task_id=task_id,
            document_id=document_id,
        )
        file_bytes, content_type = storage.download_bytes(
            object_name=document_id,
            bucket_name=minio_bucket,
        )

        task_status.progress_percent = 30
        task_status.message = "Extracting text from document."
        await _save_task_state(redis, task_status)

        # Step 2: Extract text
        logger.info(
            "document_text_extraction_start",
            task_id=task_id,
            document_id=document_id,
            content_type=content_type,
        )
        raw_text = extract_text(file_bytes, content_type)

        task_status.progress_percent = 50
        task_status.message = "Running summarisation engine."
        await _save_task_state(redis, task_status)

        # Step 3: Summarise
        logger.info("document_summarisation_start", task_id=task_id)
        config = SummarisationConfig(
            num_sentences=num_sentences,
            extract_metadata=extract_metadata,
        )
        result = summarise_text(raw_text, config=config)

        task_status.progress_percent = 80
        task_status.message = "Caching result."
        await _save_task_state(redis, task_status)

        # Step 4: Cache result in Redis
        await save_summary_result(redis, task_id, result, ttl=cache_ttl)

        # Step 5: Mark task completed
        task_status.status = TaskState.COMPLETED
        task_status.progress_percent = 100
        task_status.message = (
            f"Summarisation completed. {result.sentence_count} sentences "
            f"selected from {result.original_word_count} words "
            f"(compression ratio: {result.compression_ratio:.1%})."
        )
        task_status.completed_at = datetime.utcnow()
        task_status.result = result
        await _save_task_state(redis, task_status)

        logger.info(
            "document_summarisation_complete",
            task_id=task_id,
            document_id=document_id,
            sentence_count=result.sentence_count,
            compression_ratio=result.compression_ratio,
        )

        return result

    except Exception as exc:
        # Mark task as failed
        task_status.status = TaskState.FAILED
        task_status.progress_percent = 0
        task_status.message = "Summarisation failed."
        task_status.error_detail = str(exc)
        await _save_task_state(redis, task_status)

        logger.error(
            "document_summarisation_failed",
            task_id=task_id,
            error=str(exc),
        )
        raise


# -- ML-based document processing pipeline ---------------------------------


async def process_document_ml(
    document_id: str,
    task_id: str,
    redis: RedisClient,
    storage: MinIOStorage,
    minio_bucket: str,
    ml_config: Optional[MLSummarisationConfig] = None,
    cache_ttl: int = _RESULT_CACHE_TTL,
) -> SummaryResult:
    """
    Execute the ML-based document summarisation pipeline.

    Uses BigBird-PEGASUS for chunked abstractive summarisation with
    optional LLaMA 3 refinement and NLI consistency scoring.

    Steps:

    1. Fetch document from MinIO.
    2. Extract text.
    3. Run the ML summarisation pipeline (chunk -> BigBird -> refine).
    4. Convert the ML response to a SummaryResult for caching.
    5. Cache and update task state.

    Args:
        document_id: Document identifier in MinIO.
        task_id: Unique task identifier.
        redis: Connected Redis client.
        storage: MinIO storage wrapper.
        minio_bucket: MinIO bucket name.
        ml_config: ML pipeline configuration.
        cache_ttl: TTL for cached results.

    Returns:
        A :class:`SummaryResult` for backward compatibility with
        the task status polling endpoints.
    """
    created_at = datetime.utcnow()

    task_status = TaskStatus(
        task_id=task_id,
        document_id=document_id,
        status=TaskState.PROCESSING,
        progress_percent=10,
        message="Fetching document from storage.",
        created_at=created_at,
    )
    await _save_task_state(redis, task_status)

    try:
        # Fetch document
        file_bytes, content_type = storage.download_bytes(
            object_name=document_id,
            bucket_name=minio_bucket,
        )

        task_status.progress_percent = 25
        task_status.message = "Extracting text from document."
        await _save_task_state(redis, task_status)

        raw_text = extract_text(file_bytes, content_type)

        task_status.progress_percent = 40
        task_status.message = "Running ML summarisation pipeline (BigBird-PEGASUS)."
        await _save_task_state(redis, task_status)

        # Run ML pipeline
        if ml_config is None:
            ml_config = MLSummarisationConfig()

        ml_response = summarise_document(raw_text, config=ml_config)

        task_status.progress_percent = 85
        task_status.message = "Caching result."
        await _save_task_state(redis, task_status)

        # Convert ML response to SummaryResult for backward compatibility
        result = SummaryResult(
            summary_text=ml_response.summary,
            key_findings=ml_response.key_insights,
            recommendations=[],
            regulatory_refs=[],
            dates_deadlines=[],
            word_count=ml_response.metadata.get("summary_word_count", 0),
            original_word_count=ml_response.metadata.get("original_word_count", 0),
            compression_ratio=ml_response.metadata.get("compression_ratio", 0.0),
            sentence_count=len(ml_response.summary.split(". ")),
            processing_time_ms=ml_response.metadata.get("processing_time_ms", 0.0),
        )

        await save_summary_result(redis, task_id, result, ttl=cache_ttl)

        task_status.status = TaskState.COMPLETED
        task_status.progress_percent = 100
        task_status.message = (
            f"ML summarisation completed. "
            f"Mode: {ml_response.metadata.get('mode_used', 'bigbird')}. "
            f"Confidence: {ml_response.confidence_score:.2%}."
        )
        task_status.completed_at = datetime.utcnow()
        task_status.result = result
        await _save_task_state(redis, task_status)

        logger.info(
            "ml_document_summarisation_complete",
            task_id=task_id,
            document_id=document_id,
            mode=ml_response.metadata.get("mode_used"),
            confidence=ml_response.confidence_score,
        )

        return result

    except Exception as exc:
        task_status.status = TaskState.FAILED
        task_status.progress_percent = 0
        task_status.message = "ML summarisation failed."
        task_status.error_detail = str(exc)
        await _save_task_state(redis, task_status)

        logger.error(
            "ml_document_summarisation_failed",
            task_id=task_id,
            error=str(exc),
        )
        raise
