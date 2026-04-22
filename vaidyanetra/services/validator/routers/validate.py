"""
Validation API endpoints.

Provides endpoints for validating uploaded documents and raw text
against Indian healthcare compliance rules, querying task status,
and retrieving validation reports.

All endpoints are prefixed with ``/api/v1/validate`` and require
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
    Path,
    Query,
    Request,
    status,
)

from vaidyanetra.common.auth import get_current_user, require_permission, Permission
from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.common.utils.redis import RedisClient, get_redis
from vaidyanetra.common.utils.storage import MinIOStorage, get_storage
from vaidyanetra.services.validator.config import (
    ValidatorSettings,
    get_validator_settings,
)
from vaidyanetra.services.validator.schemas import (
    SubmissionValidationRequest,
    SubmissionValidationResponse,
    TaskState,
    TaskStatus,
    ValidateDocumentResponse,
    ValidateTextRequest,
    ValidateTextResponse,
    ValidationReport,
)
from vaidyanetra.services.validator.services.processor import (
    get_task_status,
    get_validation_report,
    process_document,
)
from vaidyanetra.services.validator.services.validator import validate_text
from vaidyanetra.services.validator.services.completeness_checker import (
    check_completeness,
)
from vaidyanetra.services.validator.services.sae_classifier import (
    classify_submission,
)
from vaidyanetra.services.validator.services.duplicate_detector import (
    detect_duplicates,
)
from vaidyanetra.services.validator.services.validation_scorer import (
    compute_validation_score,
)

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1/validate",
    tags=["validate"],
)


# -- Dependency shortcuts ----------------------------------------------------


async def _get_settings() -> ValidatorSettings:
    """FastAPI dependency returning validator settings."""
    return get_validator_settings()


async def _get_redis_client() -> RedisClient:
    """FastAPI dependency returning a connected Redis client."""
    return await get_redis()


async def _get_minio_storage() -> MinIOStorage:
    """FastAPI dependency returning the MinIO storage singleton."""
    return get_storage()


# -- POST /api/v1/validate/text ----------------------------------------------


@router.post(
    "/text",
    response_model=ValidateTextResponse,
    status_code=status.HTTP_200_OK,
    summary="Validate raw text",
    description=(
        "Accept a JSON body containing raw text and return a validation "
        "report with compliance findings against Indian healthcare rules."
    ),
)
async def validate_text_endpoint(
    body: ValidateTextRequest,
    request: Request,
    current_user=Depends(require_permission(Permission.VALIDATE_RUN)),
    settings: ValidatorSettings = Depends(_get_settings),
) -> ValidateTextResponse:
    """
    Synchronously validate the provided raw text.

    The request body must include the ``text`` field. Optionally specify
    ``rule_categories`` to limit which rule groups are applied.

    Args:
        body: Validated request body.
        request: Starlette request (used for request-ID propagation).
        current_user: Authenticated user from JWT middleware.
        settings: Validator configuration.

    Returns:
        A :class:`ValidateTextResponse` with the full validation report.
    """
    request_id = getattr(request.state, "request_id", None)
    logger.info(
        "validate_text_request",
        request_id=request_id,
        text_length=len(body.text),
        rule_categories=body.rule_categories or "all",
    )

    report = validate_text(
        body.text,
        rule_categories=body.rule_categories,
        severity_threshold=settings.VALIDATOR_SEVERITY_THRESHOLD,
    )

    logger.info(
        "validate_text_complete",
        request_id=request_id,
        total_findings=report.total_findings,
        compliance_score=report.compliance_score,
        is_compliant=report.is_compliant,
        processing_time_ms=report.processing_time_ms,
    )

    return ValidateTextResponse(
        report=report,
        request_id=request_id,
    )


# -- POST /api/v1/validate/submission ----------------------------------------


@router.post(
    "/submission",
    response_model=SubmissionValidationResponse,
    status_code=status.HTTP_200_OK,
    summary="Validate a regulatory submission (ML pipeline)",
    description=(
        "Run a comprehensive ML-powered validation pipeline on a regulatory "
        "submission. Includes completeness checking, SAE classification, "
        "duplicate detection, and XGBoost validation scoring with SHAP "
        "explainability."
    ),
)
async def validate_submission_endpoint(
    body: SubmissionValidationRequest,
    request: Request,
    current_user=Depends(require_permission(Permission.VALIDATE_RUN)),
    settings: ValidatorSettings = Depends(_get_settings),
) -> SubmissionValidationResponse:
    """
    Unified ML validation endpoint for regulatory submissions.

    Runs up to four validation modules (each independently toggleable):

    1. **Completeness Checker** -- schema-driven field presence validation.
    2. **SAE Classification** -- DeBERTa severity classification.
    3. **Duplicate Detection** -- sentence embedding similarity.
    4. **Validation Scorer** -- XGBoost completeness scoring + SHAP.

    Also runs the existing rule-based validation engine for compliance
    findings (consent, PII, date format, etc.).

    Args:
        body: Validated request body with text and module toggles.
        request: Starlette request (for request-ID).
        current_user: Authenticated user from JWT middleware.
        settings: Validator configuration.

    Returns:
        A :class:`SubmissionValidationResponse` with all validation
        outputs, compliance score, and processing time.
    """
    import time as _time

    request_id = getattr(request.state, "request_id", None)
    start_time = _time.perf_counter()

    logger.info(
        "submission_validation_request",
        request_id=request_id,
        text_length=len(body.text),
        completeness=body.run_completeness,
        sae=body.run_sae_classification,
        duplicates=body.run_duplicate_detection,
        scoring=body.run_validation_scoring,
    )

    response = SubmissionValidationResponse(request_id=request_id)
    completeness_ratio = 0.0

    # Module 1: Completeness Check
    if body.run_completeness:
        try:
            missing_fields, completeness_ratio = check_completeness(
                body.text,
                schema_path=settings.VALIDATOR_SCHEMA_PATH,
            )
            response.missing_fields = missing_fields
            logger.info(
                "completeness_check_done",
                missing=len(missing_fields),
                ratio=completeness_ratio,
            )
        except Exception as exc:
            logger.error("completeness_check_failed", error=str(exc))

    # Module 2: SAE Classification
    if body.run_sae_classification:
        try:
            classifications = classify_submission(
                body.text,
                confidence_threshold=settings.VALIDATOR_SAE_CONFIDENCE_THRESHOLD,
            )
            response.sae_classifications = classifications
            logger.info(
                "sae_classification_done",
                num_classified=len(classifications),
            )
        except RuntimeError as exc:
            logger.warning("sae_classifier_unavailable", error=str(exc))
        except Exception as exc:
            logger.error("sae_classification_failed", error=str(exc))

    # Module 3: Duplicate Detection
    if body.run_duplicate_detection:
        try:
            entries = body.entries if body.entries else None
            duplicates = detect_duplicates(
                body.text,
                entries=entries,
                similarity_threshold=settings.VALIDATOR_DUPLICATE_SIMILARITY_THRESHOLD,
            )
            response.duplicate_matches = duplicates
            logger.info(
                "duplicate_detection_done",
                num_duplicates=len(duplicates),
            )
        except RuntimeError as exc:
            logger.warning("embedding_model_unavailable", error=str(exc))
        except Exception as exc:
            logger.error("duplicate_detection_failed", error=str(exc))

    # Module 4: XGBoost Validation Scoring
    if body.run_validation_scoring:
        try:
            score_result = compute_validation_score(
                body.text,
                completeness_ratio=completeness_ratio,
                shap_enabled=settings.VALIDATOR_SHAP_ENABLED,
                max_shap_features=settings.VALIDATOR_SHAP_MAX_FEATURES,
            )
            response.validation_score = score_result
            logger.info(
                "validation_scoring_done",
                score=score_result.validation_score,
            )
        except RuntimeError as exc:
            logger.warning("xgboost_model_unavailable", error=str(exc))
        except Exception as exc:
            logger.error("validation_scoring_failed", error=str(exc))

    # Rule-based findings (always run)
    try:
        report = validate_text(
            body.text,
            rule_categories=body.rule_categories,
            severity_threshold=settings.VALIDATOR_SEVERITY_THRESHOLD,
        )
        response.rule_findings = report.findings
    except Exception as exc:
        logger.error("rule_validation_failed", error=str(exc))
        report = None

    # Compute overall compliance score
    _compute_overall_score(response, report, completeness_ratio)

    elapsed_ms = (_time.perf_counter() - start_time) * 1000
    response.processing_time_ms = round(elapsed_ms, 2)

    logger.info(
        "submission_validation_complete",
        request_id=request_id,
        compliance_score=response.overall_compliance_score,
        is_compliant=response.is_compliant,
        processing_time_ms=response.processing_time_ms,
    )

    return response


def _compute_overall_score(
    response: SubmissionValidationResponse,
    report: ValidationReport | None,
    completeness_ratio: float,
) -> None:
    """Compute the combined overall compliance score."""
    components: list[tuple[float, float]] = []  # (score, weight)

    # Rule-based compliance score (weight: 30%)
    if report is not None:
        components.append((report.compliance_score / 100.0, 0.30))

    # Completeness ratio (weight: 25%)
    if completeness_ratio > 0:
        components.append((completeness_ratio, 0.25))

    # XGBoost validation score (weight: 25%)
    if response.validation_score is not None:
        components.append((response.validation_score.validation_score, 0.25))

    # Duplicate penalty (weight: 10%)
    dup_penalty = min(len(response.duplicate_matches) * 0.1, 0.5)
    components.append((max(0.0, 1.0 - dup_penalty), 0.10))

    # SAE severity penalty (weight: 10%)
    sae_penalty = 0.0
    for cls in response.sae_classifications:
        if cls.label == "fatal":
            sae_penalty += 0.3
        elif cls.label == "serious":
            sae_penalty += 0.15
    sae_penalty = min(sae_penalty, 0.5)
    components.append((max(0.0, 1.0 - sae_penalty), 0.10))

    if components:
        total_weight = sum(w for _, w in components)
        weighted_sum = sum(s * w for s, w in components)
        overall = (weighted_sum / total_weight) * 100.0 if total_weight > 0 else 0.0
    else:
        overall = 100.0

    response.overall_compliance_score = round(max(0.0, min(100.0, overall)), 1)

    # Determine compliance: no critical/error findings and score > 60
    has_errors = any(
        f.severity.value in ("error", "critical")
        for f in response.rule_findings
    )
    has_required_missing = any(
        f.required and f.severity.value in ("error", "critical")
        for f in response.missing_fields
    )
    response.is_compliant = (
        not has_errors
        and not has_required_missing
        and response.overall_compliance_score >= 60.0
    )


# -- POST /api/v1/validate/document/{document_id} ----------------------------


@router.post(
    "/document/{document_id}",
    response_model=ValidateDocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Validate a document from object storage",
    description=(
        "Accept a document ID referencing a file already stored in "
        "MinIO, queue it for asynchronous validation, and return a "
        "task ID for polling."
    ),
)
async def validate_document_endpoint(
    background_tasks: BackgroundTasks,
    request: Request,
    document_id: str = Path(
        ..., description="Document ID referencing a file in MinIO."
    ),
    rule_categories: Optional[str] = Query(
        default=None,
        description=(
            "Comma-separated list of rule categories to apply "
            "(e.g. 'consent,pii,structure'). Omit to apply all."
        ),
    ),
    current_user=Depends(require_permission(Permission.VALIDATE_RUN)),
    settings: ValidatorSettings = Depends(_get_settings),
    redis: RedisClient = Depends(_get_redis_client),
    storage: MinIOStorage = Depends(_get_minio_storage),
) -> ValidateDocumentResponse:
    """
    Queue a document for asynchronous validation.

    The document is fetched from MinIO by ``document_id``. Processing
    happens in a background task; the endpoint returns immediately with
    a task ID that can be polled via
    ``GET /api/v1/validate/status/{task_id}``.

    Args:
        background_tasks: FastAPI background task runner.
        request: Starlette request.
        document_id: Document identifier in MinIO.
        rule_categories: Optional comma-separated rule categories.
        current_user: Authenticated user.
        settings: Validator configuration.
        redis: Redis client for task state.
        storage: MinIO storage for document retrieval.

    Returns:
        A :class:`ValidateDocumentResponse` containing the task and
        document identifiers.

    Raises:
        HTTPException 404: If the document is not found in MinIO.
    """
    # Verify document exists in MinIO
    object_prefix = f"{settings.VALIDATOR_MINIO_PREFIX}/{document_id}"
    try:
        objects = storage.list_objects(prefix=object_prefix)
        if not objects:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"Document '{document_id}' not found in object storage."
                ),
            )
        object_key = objects[0]
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "minio_lookup_failed",
            document_id=document_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Document '{document_id}' not found in object storage."
            ),
        )

    # Fetch document bytes
    file_bytes = storage.download_bytes(object_key)
    content_type = "application/pdf" if object_key.endswith(".pdf") else "text/plain"
    filename = object_key.rsplit("/", 1)[-1] if "/" in object_key else object_key

    # Parse optional rule categories
    parsed_categories: Optional[list[str]] = None
    if rule_categories:
        parsed_categories = [
            c.strip().lower()
            for c in rule_categories.split(",")
            if c.strip()
        ]

    # Generate identifiers
    task_id = f"task-{uuid.uuid4()}"
    created_at = datetime.utcnow()

    # Persist initial task state
    initial_status = TaskStatus(
        task_id=task_id,
        document_id=document_id,
        status=TaskState.PENDING,
        progress_percent=0,
        message="Document accepted for validation.",
        created_at=created_at,
    )
    await redis.set(
        f"validator:task:{task_id}",
        initial_status.model_dump(mode="json"),
        ttl=7 * 24 * 3600,
    )

    logger.info(
        "document_validation_accepted",
        task_id=task_id,
        document_id=document_id,
        filename=filename,
        content_type=content_type,
        file_size=len(file_bytes),
    )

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
        minio_prefix=settings.VALIDATOR_MINIO_PREFIX,
        rule_categories=parsed_categories,
        severity_threshold=settings.VALIDATOR_SEVERITY_THRESHOLD,
    )

    return ValidateDocumentResponse(
        task_id=task_id,
        document_id=document_id,
        status=TaskState.PENDING,
        message="Document accepted for validation.",
        created_at=created_at,
    )


# -- GET /api/v1/validate/status/{task_id} -----------------------------------


@router.get(
    "/status/{task_id}",
    response_model=TaskStatus,
    summary="Get validation task status",
    description="Poll the current status of a validation task.",
)
async def get_task_status_endpoint(
    task_id: str,
    current_user=Depends(require_permission(Permission.VALIDATE_READ)),
    redis: RedisClient = Depends(_get_redis_client),
) -> TaskStatus:
    """
    Retrieve the current status of a validation task.

    Args:
        task_id: Unique task identifier returned by the document
            validation endpoint.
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


# -- GET /api/v1/validate/report/{document_id} ------------------------------


@router.get(
    "/report/{document_id}",
    response_model=ValidationReport,
    summary="Get validation report",
    description=(
        "Retrieve the detailed validation report for a document, "
        "including all compliance findings and the compliance score."
    ),
)
async def get_report_endpoint(
    document_id: str,
    current_user=Depends(require_permission(Permission.VALIDATE_READ)),
    redis: RedisClient = Depends(_get_redis_client),
) -> ValidationReport:
    """
    Retrieve the validation report for a processed document.

    The report is only available after the associated task reaches
    the ``completed`` state.

    Args:
        document_id: Unique document identifier.
        current_user: Authenticated user.
        redis: Redis client.

    Returns:
        The :class:`ValidationReport` for the document.

    Raises:
        HTTPException 404: If no report exists for the document ID.
    """
    report = await get_validation_report(redis, document_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No validation report found for document '{document_id}'. "
                "The document may still be processing or the ID is invalid."
            ),
        )
    return report
