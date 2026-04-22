"""
Document processor for the Comparator service.

Handles the end-to-end lifecycle of document comparison:

1. Fetch source and target documents from MinIO.
2. Extract plain text from each document.
3. Run the comparison engine to produce a diff report.
4. Persist task state and the comparison report in Redis.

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
from vaidyanetra.services.comparator.schemas import (
    ComparisonReport,
    TaskState,
    TaskStatus,
)
from vaidyanetra.services.comparator.services.comparator import compare_texts

logger = get_logger(__name__)

# Redis key prefixes for task state
_TASK_KEY_PREFIX = "comparator:task:"
_REPORT_KEY_PREFIX = "comparator:report:"

# TTL for task state in Redis (7 days)
_TASK_STATE_TTL = 7 * 24 * 3600


# -- Text extraction ---------------------------------------------------------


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


# -- Task-state helpers -------------------------------------------------------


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


async def save_comparison_report(
    redis: RedisClient,
    task_id: str,
    report: ComparisonReport,
) -> None:
    """
    Persist a comparison report to Redis keyed by task ID.

    Args:
        redis: Connected Redis client.
        task_id: Unique task identifier.
        report: The comparison report to store.
    """
    key = f"{_REPORT_KEY_PREFIX}{task_id}"
    payload = report.model_dump(mode="json")
    await redis.set(key, payload, ttl=_TASK_STATE_TTL)


async def get_comparison_report(
    redis: RedisClient,
    task_id: str,
) -> Optional[ComparisonReport]:
    """
    Retrieve a comparison report from Redis.

    Args:
        redis: Connected Redis client.
        task_id: Unique task identifier.

    Returns:
        A :class:`ComparisonReport` if found, ``None`` otherwise.
    """
    key = f"{_REPORT_KEY_PREFIX}{task_id}"
    data = await redis.get(key)
    if data is None:
        return None
    if isinstance(data, str):
        data = json.loads(data)
    return ComparisonReport(**data)


# -- Helper: fetch and detect content type -----------------------------------


def _detect_content_type(object_key: str) -> str:
    """
    Infer MIME type from the object key extension.

    Args:
        object_key: MinIO object key (file path).

    Returns:
        A MIME type string.
    """
    lower = object_key.lower()
    if lower.endswith(".pdf"):
        return "application/pdf"
    if lower.endswith(".csv"):
        return "text/csv"
    return "text/plain"


# -- Document processing pipeline --------------------------------------------


async def process_documents(
    source_doc_id: str,
    target_doc_id: str,
    task_id: str,
    redis: RedisClient,
    storage: MinIOStorage,
    minio_bucket: str,
    context_lines: int = 3,
    similarity_threshold: float = 0.6,
) -> ComparisonReport:
    """
    Execute the full document comparison pipeline.

    Steps:

    1. Update task state to ``processing``.
    2. Fetch source and target documents from MinIO.
    3. Extract text from both documents.
    4. Run the comparison engine.
    5. Upload the comparison report to MinIO.
    6. Persist the report to Redis.
    7. Update task state to ``completed`` (or ``failed`` on error).

    Args:
        source_doc_id: MinIO identifier for the source document.
        target_doc_id: MinIO identifier for the target document.
        task_id: Unique task identifier.
        redis: Connected Redis client.
        storage: Configured MinIO storage wrapper.
        minio_bucket: MinIO key prefix for comparison report outputs.
        context_lines: Number of context lines around each change.
        similarity_threshold: Minimum ratio for fuzzy line matching.

    Returns:
        The :class:`ComparisonReport` containing the diff entries.

    Raises:
        ValueError: If text extraction fails for either document.
        Exception: Re-raised after updating task state to ``failed``.
    """
    created_at = datetime.utcnow()

    # Mark task as processing
    task_status = TaskStatus(
        task_id=task_id,
        status=TaskState.PROCESSING,
        progress_percent=10,
        message="Fetching documents from object storage.",
        created_at=created_at,
    )
    await _save_task_state(redis, task_status)

    try:
        # Step 1: Fetch source document
        logger.info(
            "comparator_fetch_source",
            task_id=task_id,
            source_doc_id=source_doc_id,
        )
        source_objects = storage.list_objects(prefix=source_doc_id)
        if not source_objects:
            raise ValueError(
                f"Source document '{source_doc_id}' not found in "
                "object storage."
            )
        source_key = source_objects[0]
        source_bytes = storage.download_bytes(source_key)
        source_content_type = _detect_content_type(source_key)

        # Step 2: Fetch target document
        logger.info(
            "comparator_fetch_target",
            task_id=task_id,
            target_doc_id=target_doc_id,
        )
        target_objects = storage.list_objects(prefix=target_doc_id)
        if not target_objects:
            raise ValueError(
                f"Target document '{target_doc_id}' not found in "
                "object storage."
            )
        target_key = target_objects[0]
        target_bytes = storage.download_bytes(target_key)
        target_content_type = _detect_content_type(target_key)

        task_status.progress_percent = 30
        task_status.message = "Extracting text from documents."
        await _save_task_state(redis, task_status)

        # Step 3: Extract text
        source_text = extract_text(source_bytes, source_content_type)
        target_text = extract_text(target_bytes, target_content_type)

        task_status.progress_percent = 50
        task_status.message = "Running comparison engine."
        await _save_task_state(redis, task_status)

        # Step 4: Compare
        logger.info("comparator_engine_start", task_id=task_id)
        report = compare_texts(
            source=source_text,
            target=target_text,
            context_lines=context_lines,
            similarity_threshold=similarity_threshold,
            source_document_id=source_doc_id,
            target_document_id=target_doc_id,
        )

        task_status.progress_percent = 70
        task_status.message = "Storing comparison report."
        await _save_task_state(redis, task_status)

        # Step 5: Store report in MinIO
        report_name = f"{task_id}_comparison_report.json"
        object_key = f"{minio_bucket}/{task_id}/{report_name}"
        report_bytes = json.dumps(
            report.model_dump(mode="json"), indent=2
        ).encode("utf-8")

        storage.upload_bytes(
            data=report_bytes,
            object_name=object_key,
            content_type="application/json",
        )
        logger.info(
            "comparison_report_uploaded_to_minio",
            task_id=task_id,
            object_key=object_key,
        )

        # Step 6: Persist report to Redis
        await save_comparison_report(redis, task_id, report)

        # Step 7: Mark task completed
        task_status.status = TaskState.COMPLETED
        task_status.progress_percent = 100
        task_status.message = (
            f"Comparison completed. "
            f"{report.total_changes} change(s) detected. "
            f"Similarity: {report.similarity_score:.1%}."
        )
        task_status.completed_at = datetime.utcnow()
        task_status.report = report
        await _save_task_state(redis, task_status)

        logger.info(
            "document_comparison_complete",
            task_id=task_id,
            source_doc_id=source_doc_id,
            target_doc_id=target_doc_id,
            total_changes=report.total_changes,
            similarity_score=report.similarity_score,
        )

        return report

    except Exception as exc:
        # Mark task as failed
        task_status.status = TaskState.FAILED
        task_status.progress_percent = 0
        task_status.message = "Comparison failed."
        task_status.error_detail = str(exc)
        await _save_task_state(redis, task_status)

        logger.error(
            "document_comparison_failed",
            task_id=task_id,
            error=str(exc),
        )
        raise
