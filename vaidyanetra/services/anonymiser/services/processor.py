"""
Document processor for the Anonymiser service.

Handles the end-to-end lifecycle of document anonymisation:

1. Read the uploaded file and extract plain text.
2. Run the anonymisation service (hybrid regex + NER detection).
3. Store the anonymised output in MinIO object storage.
4. Persist task state and the redaction report in Redis.

Supported input formats:

* **PDF** -- Text extraction via PyPDF2.
* **DOCX** -- Text extraction via python-docx.
* **Plain text / CSV** -- Read directly as UTF-8.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.common.utils.redis import RedisClient
from vaidyanetra.common.utils.storage import MinIOStorage
from vaidyanetra.services.anonymiser.schemas import (
    AnonymisationMode,
    DetectionStrategy,
    RedactionReport,
    RedactionType,
    TaskState,
    TaskStatus,
)
from vaidyanetra.services.anonymiser.services.anonymisation_service import (
    AnonymisationResult,
    AnonymisationService,
)
from vaidyanetra.services.anonymiser.services.document_handler import (
    extract_text,
)

logger = get_logger(__name__)

# Redis key prefixes for task state
_TASK_KEY_PREFIX = "anonymiser:task:"
_REPORT_KEY_PREFIX = "anonymiser:report:"

# TTL for task state in Redis (7 days)
_TASK_STATE_TTL = 7 * 24 * 3600


# ── Task-state helpers ──────────────────────────────────────────────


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


async def save_redaction_report(
    redis: RedisClient,
    document_id: str,
    report: RedactionReport,
) -> None:
    """
    Persist a redaction report to Redis keyed by document ID.

    Args:
        redis: Connected Redis client.
        document_id: Unique document identifier.
        report: The redaction report to store.
    """
    key = f"{_REPORT_KEY_PREFIX}{document_id}"
    payload = report.model_dump(mode="json")
    await redis.set(key, payload, ttl=_TASK_STATE_TTL)


async def get_redaction_report(
    redis: RedisClient,
    document_id: str,
) -> Optional[RedactionReport]:
    """
    Retrieve a redaction report from Redis.

    Args:
        redis: Connected Redis client.
        document_id: Unique document identifier.

    Returns:
        A :class:`RedactionReport` if found, ``None`` otherwise.
    """
    key = f"{_REPORT_KEY_PREFIX}{document_id}"
    data = await redis.get(key)
    if data is None:
        return None
    if isinstance(data, str):
        data = json.loads(data)
    return RedactionReport(**data)


# ── Document processing pipeline ────────────────────────────────────


async def process_document(
    file_bytes: bytes,
    filename: str,
    content_type: str,
    task_id: str,
    document_id: str,
    redis: RedisClient,
    storage: MinIOStorage,
    minio_prefix: str,
    anonymisation_service: AnonymisationService,
    redaction_types: Optional[list[RedactionType]] = None,
    mode: AnonymisationMode = AnonymisationMode.REDACT,
    strategy: DetectionStrategy = DetectionStrategy.HYBRID,
) -> AnonymisationResult:
    """
    Execute the full document anonymisation pipeline.

    Steps:

    1. Update task state to ``processing``.
    2. Extract text from the uploaded file (PDF, DOCX, or plain text).
    3. Run the anonymisation service (hybrid detection + replacement).
    4. Upload the anonymised output to MinIO.
    5. Persist the redaction report to Redis.
    6. Update task state to ``completed`` (or ``failed`` on error).

    Args:
        file_bytes: Raw bytes of the uploaded document.
        filename: Original filename.
        content_type: MIME type of the document.
        task_id: Unique task identifier.
        document_id: Unique document identifier.
        redis: Connected Redis client.
        storage: Configured MinIO storage wrapper.
        minio_prefix: MinIO key prefix for anonymised outputs.
        anonymisation_service: The anonymisation service instance.
        redaction_types: Optional subset of PII types to redact.
        mode: Anonymisation mode (redact or pseudonymise).
        strategy: Detection strategy (hybrid, regex_only, ner_only).

    Returns:
        The :class:`AnonymisationResult` containing the anonymised
        text and report.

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
        task_status.message = "Running anonymisation engine."
        await _save_task_state(redis, task_status)

        # Step 2: Anonymise
        logger.info(
            "document_anonymisation_start",
            task_id=task_id,
            mode=mode.value,
            strategy=strategy.value,
        )
        result: AnonymisationResult = await anonymisation_service.anonymise(
            raw_text,
            mode=mode,
            strategy=strategy,
            redaction_types=redaction_types,
            include_report=True,
        )

        task_status.progress_percent = 70
        task_status.message = "Uploading anonymised document."
        await _save_task_state(redis, task_status)

        # Step 3: Store anonymised output in MinIO
        sanitised_name = filename.rsplit(".", 1)[0] + "_anonymised.txt"
        object_key = f"{minio_prefix}/{document_id}/{sanitised_name}"
        anonymised_bytes = result.anonymised_text.encode("utf-8")

        storage.upload_bytes(
            data=anonymised_bytes,
            object_name=object_key,
            content_type="text/plain",
        )
        logger.info(
            "document_uploaded_to_minio",
            task_id=task_id,
            object_key=object_key,
        )

        # Step 4: Persist redaction report
        await save_redaction_report(redis, document_id, result.report)

        # Step 5: Generate download URL
        download_url = storage.presigned_url(object_key)

        # Step 6: Mark task completed
        task_status.status = TaskState.COMPLETED
        task_status.progress_percent = 100
        task_status.message = (
            f"Anonymisation completed. "
            f"{result.report.total_redactions} redaction(s) applied "
            f"({mode.value} mode, {strategy.value} strategy)."
        )
        task_status.completed_at = datetime.utcnow()
        task_status.report = result.report
        task_status.download_url = download_url
        await _save_task_state(redis, task_status)

        logger.info(
            "document_anonymisation_complete",
            task_id=task_id,
            document_id=document_id,
            total_redactions=result.report.total_redactions,
            mode=mode.value,
            strategy=strategy.value,
        )

        return result

    except Exception as exc:
        # Mark task as failed
        task_status.status = TaskState.FAILED
        task_status.progress_percent = 0
        task_status.message = "Anonymisation failed."
        task_status.error_detail = str(exc)
        await _save_task_state(redis, task_status)

        logger.error(
            "document_anonymisation_failed",
            task_id=task_id,
            error=str(exc),
        )
        raise
