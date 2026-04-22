"""
Pydantic v2 request and response schemas for the Validator service.

All schemas use ``model_config = ConfigDict(...)`` for Pydantic v2
compatibility and include ``json_schema_extra`` examples for OpenAPI
documentation.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


# -- Enums ------------------------------------------------------------------


class ValidationSeverity(str, enum.Enum):
    """Severity levels for compliance validation findings."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class TaskState(str, enum.Enum):
    """
    Processing states for a validation task.

    Attributes:
        PENDING: Task accepted but not yet started.
        PROCESSING: Task is actively being processed.
        COMPLETED: Task finished successfully.
        FAILED: Task encountered an unrecoverable error.
    """

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# -- Validation finding -----------------------------------------------------


class ValidationFinding(BaseModel):
    """
    A single compliance finding discovered during validation.

    Attributes:
        rule_id: Unique identifier for the rule that triggered.
        severity: Severity level of the finding.
        message: Human-readable description of the finding.
        location: Location in the document (line number or section name).
        suggestion: Recommended remediation action.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "rule_id": "IND-HC-001",
                "severity": "error",
                "message": "Patient consent clause is missing.",
                "location": "Section: Patient Info",
                "suggestion": (
                    "Add a patient consent clause as required by "
                    "Indian Clinical Establishments Act."
                ),
            }
        }
    )

    rule_id: str = Field(
        ..., description="Unique identifier of the triggered rule."
    )
    severity: ValidationSeverity = Field(
        ..., description="Severity level of the finding."
    )
    message: str = Field(
        ..., description="Human-readable description of the finding."
    )
    location: str = Field(
        default="",
        description="Location in the document (line or section).",
    )
    suggestion: str = Field(
        default="",
        description="Recommended remediation action.",
    )


# -- Validation report ------------------------------------------------------


class ValidationReport(BaseModel):
    """
    Summary report of all findings from a validation run.

    Attributes:
        document_id: Identifier of the validated document.
        total_findings: Total number of findings.
        findings_by_severity: Count of findings grouped by severity.
        findings: Ordered list of individual findings.
        is_compliant: Whether the document passes all mandatory rules.
        compliance_score: Numeric score from 0.0 (non-compliant) to
            100.0 (fully compliant).
        processing_time_ms: Time taken to process in milliseconds.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_id": "doc-550e8400-e29b-41d4-a716-446655440001",
                "total_findings": 3,
                "findings_by_severity": {
                    "error": 1,
                    "warning": 1,
                    "info": 1,
                },
                "findings": [],
                "is_compliant": False,
                "compliance_score": 72.5,
                "processing_time_ms": 18.4,
            }
        }
    )

    document_id: str = Field(
        default="", description="Identifier of the validated document."
    )
    total_findings: int = Field(
        ..., ge=0, description="Total number of findings."
    )
    findings_by_severity: dict[str, int] = Field(
        default_factory=dict,
        description="Count of findings grouped by severity level.",
    )
    findings: list[ValidationFinding] = Field(
        default_factory=list,
        description="Individual validation findings.",
    )
    is_compliant: bool = Field(
        ...,
        description="Whether the document passes all mandatory rules.",
    )
    compliance_score: float = Field(
        default=100.0,
        ge=0.0,
        le=100.0,
        description="Compliance score from 0.0 to 100.0.",
    )
    processing_time_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Processing duration in milliseconds.",
    )


# -- ML validation schemas --------------------------------------------------


class MissingField(BaseModel):
    """A field missing from the regulatory submission."""

    field_name: str = Field(..., description="Name of the missing field.")
    section: str = Field(default="", description="Section where the field is expected.")
    required: bool = Field(default=True, description="Whether this field is mandatory.")
    severity: ValidationSeverity = Field(
        default=ValidationSeverity.ERROR,
        description="Severity of the missing field.",
    )


class SAEClassification(BaseModel):
    """Serious Adverse Event severity classification result."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "label": "serious",
                "confidence": 0.92,
                "probabilities": {
                    "non_serious": 0.05,
                    "serious": 0.92,
                    "fatal": 0.03,
                },
                "flagged_text": "Patient experienced severe hepatotoxicity...",
            }
        }
    )

    label: str = Field(..., description="Predicted SAE severity class.")
    confidence: float = Field(
        ..., ge=0.0, le=1.0,
        description="Model confidence in the predicted label.",
    )
    probabilities: dict[str, float] = Field(
        default_factory=dict,
        description="Per-class probability distribution.",
    )
    flagged_text: str = Field(
        default="",
        description="Text segment that triggered the classification.",
    )


class DuplicateMatch(BaseModel):
    """A pair of entries detected as potential duplicates."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "entry_a_index": 0,
                "entry_b_index": 3,
                "entry_a_text": "Patient reported nausea on Day 5...",
                "entry_b_text": "Nausea was reported by the patient on Day 5...",
                "similarity_score": 0.93,
            }
        }
    )

    entry_a_index: int = Field(..., description="Index of the first entry.")
    entry_b_index: int = Field(..., description="Index of the second entry.")
    entry_a_text: str = Field(default="", description="Text of the first entry.")
    entry_b_text: str = Field(default="", description="Text of the second entry.")
    similarity_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="Cosine similarity between the two entries.",
    )


class SHAPExplanation(BaseModel):
    """SHAP feature importance for the validation score."""

    feature_name: str = Field(..., description="Feature name.")
    shap_value: float = Field(..., description="SHAP contribution to the score.")
    feature_value: float = Field(
        default=0.0,
        description="Actual feature value used in scoring.",
    )


class ValidationScoreResult(BaseModel):
    """XGBoost-based structured validation score with explainability."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "validation_score": 0.78,
                "completeness_ratio": 0.85,
                "shap_explanations": [
                    {
                        "feature_name": "has_consent_clause",
                        "shap_value": 0.12,
                        "feature_value": 1.0,
                    },
                ],
                "feature_vector": {},
            }
        }
    )

    validation_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="Overall validation score from XGBoost (0.0 -- 1.0).",
    )
    completeness_ratio: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Ratio of present required fields to total required fields.",
    )
    shap_explanations: list[SHAPExplanation] = Field(
        default_factory=list,
        description="SHAP feature importance for the score.",
    )
    feature_vector: dict[str, float] = Field(
        default_factory=dict,
        description="Feature vector used for scoring.",
    )


class SubmissionValidationRequest(BaseModel):
    """Request body for the unified submission validation endpoint."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "Patient Name: Rajesh Kumar\nDiagnosis: ...",
                "entries": ["Patient reported nausea on Day 5..."],
                "run_completeness": True,
                "run_sae_classification": True,
                "run_duplicate_detection": True,
                "run_validation_scoring": True,
            }
        }
    )

    text: str = Field(
        ...,
        min_length=1,
        max_length=5_000_000,
        description="Full regulatory submission text.",
    )
    entries: list[str] = Field(
        default_factory=list,
        description=(
            "Individual entries/records for duplicate detection. "
            "When empty, sentences are extracted from text automatically."
        ),
    )
    run_completeness: bool = Field(
        default=True, description="Run schema-based completeness check.",
    )
    run_sae_classification: bool = Field(
        default=True, description="Run DeBERTa SAE severity classification.",
    )
    run_duplicate_detection: bool = Field(
        default=True, description="Run sentence-embedding duplicate detection.",
    )
    run_validation_scoring: bool = Field(
        default=True, description="Run XGBoost structured validation scoring.",
    )
    rule_categories: Optional[list[str]] = Field(
        default=None,
        description="Optional subset of rule categories for completeness check.",
    )


class SubmissionValidationResponse(BaseModel):
    """Response from the unified submission validation endpoint."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "missing_fields": [],
                "sae_classifications": [],
                "duplicate_matches": [],
                "validation_score": None,
                "rule_findings": [],
                "overall_compliance_score": 82.5,
                "is_compliant": False,
                "processing_time_ms": 1250.3,
                "request_id": "req-abc123",
            }
        }
    )

    missing_fields: list[MissingField] = Field(
        default_factory=list,
        description="Fields missing from the submission.",
    )
    sae_classifications: list[SAEClassification] = Field(
        default_factory=list,
        description="SAE severity classifications for flagged content.",
    )
    duplicate_matches: list[DuplicateMatch] = Field(
        default_factory=list,
        description="Pairs of entries detected as potential duplicates.",
    )
    validation_score: Optional[ValidationScoreResult] = Field(
        default=None,
        description="XGBoost-based structured validation score.",
    )
    rule_findings: list[ValidationFinding] = Field(
        default_factory=list,
        description="Rule-based compliance findings.",
    )
    overall_compliance_score: float = Field(
        default=100.0, ge=0.0, le=100.0,
        description="Combined compliance score (0.0 -- 100.0).",
    )
    is_compliant: bool = Field(
        default=True,
        description="Whether the submission passes all mandatory checks.",
    )
    processing_time_ms: float = Field(
        default=0.0, ge=0.0,
        description="Total processing time in milliseconds.",
    )
    request_id: Optional[str] = Field(
        default=None, description="Request correlation ID.",
    )


# -- Request schemas --------------------------------------------------------


class ValidateTextRequest(BaseModel):
    """
    Request body for the synchronous text-validation endpoint.

    Attributes:
        text: The raw text to validate.
        rule_categories: Optional list of rule categories to apply.
            When ``None``, all categories are applied.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": (
                    "Patient Name: Rajesh Kumar\n"
                    "Aadhaar: 1234 5678 9012\n"
                    "Diagnosis: Type-2 Diabetes"
                ),
                "rule_categories": None,
            }
        }
    )

    text: str = Field(
        ...,
        min_length=1,
        max_length=500_000,
        description="Raw text to validate.",
    )
    rule_categories: Optional[list[str]] = Field(
        default=None,
        description=(
            "Subset of rule categories to apply. "
            "None means all categories."
        ),
    )


# -- Response schemas -------------------------------------------------------


class ValidateTextResponse(BaseModel):
    """
    Response from the synchronous text-validation endpoint.

    Attributes:
        report: The full validation report.
        request_id: Correlation ID for tracing.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "report": None,
                "request_id": "req-abc123",
            }
        }
    )

    report: ValidationReport = Field(
        ..., description="Full validation report."
    )
    request_id: Optional[str] = Field(
        default=None, description="Request correlation ID."
    )


class ValidateDocumentResponse(BaseModel):
    """
    Response from the asynchronous document-validation endpoint.

    Documents are processed asynchronously. This response returns a
    ``task_id`` that can be polled for status.

    Attributes:
        task_id: Unique identifier for the background processing task.
        document_id: Unique identifier for the document being validated.
        status: Initial task status (always ``pending``).
        message: Human-readable status message.
        created_at: Timestamp when the task was created.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "task_id": "task-550e8400-e29b-41d4-a716-446655440000",
                "document_id": "doc-550e8400-e29b-41d4-a716-446655440001",
                "status": "pending",
                "message": "Document accepted for validation.",
                "created_at": "2025-01-15T10:30:00Z",
            }
        }
    )

    task_id: str = Field(
        ..., description="Unique task identifier for polling."
    )
    document_id: str = Field(
        ..., description="Unique identifier for the document."
    )
    status: TaskState = Field(
        default=TaskState.PENDING,
        description="Current processing status.",
    )
    message: str = Field(
        default="Document accepted for validation.",
        description="Human-readable status message.",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Task creation timestamp.",
    )


class TaskStatus(BaseModel):
    """
    Status of an asynchronous validation task.

    Attributes:
        task_id: Unique identifier for the task.
        document_id: Associated document identifier.
        status: Current processing state.
        progress_percent: Estimated completion percentage.
        message: Human-readable status message.
        error_detail: Error description if the task failed.
        report: Validation report, available once processing completes.
        created_at: Task creation timestamp.
        completed_at: Task completion timestamp (``None`` if still running).
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "task_id": "task-550e8400-e29b-41d4-a716-446655440000",
                "document_id": "doc-550e8400-e29b-41d4-a716-446655440001",
                "status": "completed",
                "progress_percent": 100,
                "message": "Validation completed successfully.",
                "error_detail": None,
                "report": None,
                "created_at": "2025-01-15T10:30:00Z",
                "completed_at": "2025-01-15T10:30:03Z",
            }
        }
    )

    task_id: str = Field(..., description="Unique task identifier.")
    document_id: Optional[str] = Field(
        default=None, description="Associated document identifier."
    )
    status: TaskState = Field(..., description="Current processing state.")
    progress_percent: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Estimated progress percentage.",
    )
    message: str = Field(
        default="", description="Human-readable status message."
    )
    error_detail: Optional[str] = Field(
        default=None,
        description="Error description when status is 'failed'.",
    )
    report: Optional[ValidationReport] = Field(
        default=None,
        description="Validation report (populated on completion).",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Task creation timestamp.",
    )
    completed_at: Optional[datetime] = Field(
        default=None, description="Task completion timestamp."
    )
