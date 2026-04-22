"""
Document processor for the Validator service.

Handles the end-to-end lifecycle of document validation:

1. Read the uploaded file and extract plain text.
2. Run the validation engine against compliance rules.
3. Persist task state and the validation report in Redis.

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
from vaidyanetra.services.validator.schemas import (
    TaskState,
    TaskStatus,
    ValidationReport,
)
from vaidyanetra.services.validator.services.validator import validate_text

logger = get_logger(__name__)

# Redis key prefixes for task state
_TASK_KEY_PREFIX = "validator:task:"
_REPORT_KEY_PREFIX = "validator:report:"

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


async def save_validation_report(
    redis: RedisClient,
    document_id: str,
    report: ValidationReport,
) -> None:
    """
    Persist a validation report to Redis keyed by document ID.

    Args:
        redis: Connected Redis client.
        document_id: Unique document identifier.
        report: The validation report to store.
    """
    key = f"{_REPORT_KEY_PREFIX}{document_id}"
    payload = report.model_dump(mode="json")
    await redis.set(key, payload, ttl=_TASK_STATE_TTL)


async def get_validation_report(
    redis: RedisClient,
    document_id: str,
) -> Optional[ValidationReport]:
    """
    Retrieve a validation report from Redis.

    Args:
        redis: Connected Redis client.
        document_id: Unique document identifier.

    Returns:
        A :class:`ValidationReport` if found, ``None`` otherwise.
    """
    key = f"{_REPORT_KEY_PREFIX}{document_id}"
    data = await redis.get(key)
    if data is None:
        return None
    if isinstance(data, str):
        data = json.loads(data)
    return ValidationReport(**data)


# -- Document processing pipeline --------------------------------------------


async def process_document(
    file_bytes: bytes,
    filename: str,
    content_type: str,
    task_id: str,
    document_id: str,
    redis: RedisClient,
    storage: MinIOStorage,
    minio_prefix: str,
    rule_categories: Optional[list[str]] = None,
    severity_threshold: str = "INFO",
) -> ValidationReport:
    """
    Execute the full document validation pipeline.

    Steps:

    1. Update task state to ``processing``.
    2. Extract text from the uploaded file.
    3. Run the validation engine.
    4. Upload the validation report to MinIO.
    5. Persist the report to Redis.
    6. Update task state to ``completed`` (or ``failed`` on error).

    Args:
        file_bytes: Raw bytes of the uploaded document.
        filename: Original filename.
        content_type: MIME type of the document.
        task_id: Unique task identifier.
        document_id: Unique document identifier.
        redis: Connected Redis client.
        storage: Configured MinIO storage wrapper.
        minio_prefix: MinIO key prefix for validation report outputs.
        rule_categories: Optional list of rule categories to apply.
        severity_threshold: Minimum severity for findings.

    Returns:
        The :class:`ValidationReport` containing the findings.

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
        message="Extracting text from document.",
        created_at=created_at,
    )
    await _save_task_state(redis, task_status)

    try:
        # Step 1: Extract text
        logger.info(
            "document_text_extraction_start",
            task_id=task_id,
            filename=filename,
            content_type=content_type,
        )
        raw_text = extract_text(file_bytes, content_type)

        task_status.progress_percent = 40
        task_status.message = "Running validation engine."
        await _save_task_state(redis, task_status)

        # Step 2: Validate
        logger.info("document_validation_start", task_id=task_id)
        report = validate_text(
            raw_text,
            rule_categories=rule_categories,
            severity_threshold=severity_threshold,
            document_id=document_id,
        )

        task_status.progress_percent = 70
        task_status.message = "Storing validation report."
        await _save_task_state(redis, task_status)

        # Step 3: Store report in MinIO
        report_name = filename.rsplit(".", 1)[0] + "_validation_report.json"
        object_key = f"{minio_prefix}/{document_id}/{report_name}"
        report_bytes = json.dumps(
            report.model_dump(mode="json"), indent=2
        ).encode("utf-8")

        storage.upload_bytes(
            data=report_bytes,
            object_name=object_key,
            content_type="application/json",
        )
        logger.info(
            "validation_report_uploaded_to_minio",
            task_id=task_id,
            object_key=object_key,
        )

        # Step 4: Persist report to Redis
        await save_validation_report(redis, document_id, report)

        # Step 5: Mark task completed
        task_status.status = TaskState.COMPLETED
        task_status.progress_percent = 100
        task_status.message = (
            f"Validation completed. "
            f"{report.total_findings} finding(s) detected. "
            f"Compliance score: {report.compliance_score}%."
        )
        task_status.completed_at = datetime.utcnow()
        task_status.report = report
        await _save_task_state(redis, task_status)

        logger.info(
            "document_validation_complete",
            task_id=task_id,
            document_id=document_id,
            total_findings=report.total_findings,
            compliance_score=report.compliance_score,
            is_compliant=report.is_compliant,
        )

        return report

    except Exception as exc:
        # Mark task as failed
        task_status.status = TaskState.FAILED
        task_status.progress_percent = 0
        task_status.message = "Validation failed."
        task_status.error_detail = str(exc)
        await _save_task_state(redis, task_status)

        logger.error(
            "document_validation_failed",
            task_id=task_id,
            error=str(exc),
        )
        raise
