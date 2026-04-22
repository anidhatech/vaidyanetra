"""
Pydantic v2 request and response schemas for the Anonymiser service.

All schemas use ``model_config = ConfigDict(...)`` for Pydantic v2
compatibility and include ``json_schema_extra`` examples for OpenAPI
documentation.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


# ── Enums ────────────────────────────────────────────────────────────


class RedactionType(str, enum.Enum):
    """Categories of personally identifiable information detected."""

    AADHAAR = "AADHAAR"
    PAN = "PAN"
    PHONE = "PHONE"
    EMAIL = "EMAIL"
    NAME = "NAME"
    DOB = "DOB"
    ADDRESS = "ADDRESS"
    DIAGNOSIS = "DIAGNOSIS"
    MEDICATION = "MEDICATION"
    PROCEDURE = "PROCEDURE"
    HOSPITAL_ID = "HOSPITAL_ID"


class TaskState(str, enum.Enum):
    """
    Processing states for an anonymisation task.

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


class AnonymisationMode(str, enum.Enum):
    """
    How detected entities should be replaced.

    Attributes:
        REDACT: Replace with opaque tokens (e.g. ``[AADHAAR]``).
        PSEUDONYMISE: Replace with realistic synthetic values.
    """

    REDACT = "redact"
    PSEUDONYMISE = "pseudonymise"


class DetectionStrategy(str, enum.Enum):
    """
    Which detection backend(s) to use.

    Attributes:
        HYBRID: Both regex and ClinicalBERT NER (default, best quality).
        REGEX_ONLY: Regex patterns only (fastest, no ML dependency).
        NER_ONLY: Transformer NER only (best for unstructured entities).
    """

    HYBRID = "hybrid"
    REGEX_ONLY = "regex_only"
    NER_ONLY = "ner_only"


# ── Redaction report ─────────────────────────────────────────────────


class RedactionEntry(BaseModel):
    """
    A single redacted item found during anonymisation.

    Attributes:
        redaction_type: Category of PII/PHI that was detected.
        original_value: The original sensitive value that was replaced.
        replacement: The replacement token or pseudonym inserted.
        start_position: Character offset where the match begins.
        end_position: Character offset where the match ends.
        confidence: Confidence score of the detection (0.0 -- 1.0).
        detection_source: Which engine detected this entity
            (``"regex"``, ``"ner"``, or ``"hybrid"``).
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "redaction_type": "AADHAAR",
                "original_value": "1234 5678 9012",
                "replacement": "[AADHAAR]",
                "start_position": 45,
                "end_position": 59,
                "confidence": 0.98,
                "detection_source": "regex",
            }
        }
    )

    redaction_type: RedactionType = Field(
        ..., description="Category of the detected PII/PHI."
    )
    original_value: str = Field(
        ..., description="The original sensitive text that was replaced."
    )
    replacement: str = Field(
        ..., description="The replacement token or pseudonym inserted into the output."
    )
    start_position: int = Field(
        ..., ge=0, description="Start character offset in the source text."
    )
    end_position: int = Field(
        ..., ge=0, description="End character offset in the source text."
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Detection confidence score.",
    )
    detection_source: str = Field(
        default="regex",
        description="Engine that detected this entity: 'regex', 'ner', or 'hybrid'.",
    )


class RedactionReport(BaseModel):
    """
    Summary report of all redactions performed on a document or text.

    Attributes:
        total_redactions: Total number of redactions applied.
        redaction_counts: Mapping from redaction type to count.
        entries: Ordered list of individual redaction entries.
        processing_time_ms: Time taken to process in milliseconds.
        detection_strategy: Which detection backend was used.
        mode: Whether entities were redacted or pseudonymised.
        regex_detections: Count from the regex engine.
        ner_detections: Count from the NER engine.
        boosted_detections: Count of confidence-boosted entities.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "total_redactions": 5,
                "redaction_counts": {"AADHAAR": 1, "PHONE": 2, "EMAIL": 1, "NAME": 1},
                "entries": [],
                "processing_time_ms": 42.5,
                "detection_strategy": "hybrid",
                "mode": "redact",
            }
        }
    )

    total_redactions: int = Field(
        ..., ge=0, description="Total number of redactions applied."
    )
    redaction_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Count of redactions by type.",
    )
    entries: list[RedactionEntry] = Field(
        default_factory=list,
        description="Individual redaction entries with positions.",
    )
    processing_time_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Processing duration in milliseconds.",
    )
    detection_strategy: str = Field(
        default="hybrid",
        description="Detection backend used: 'hybrid', 'regex_only', or 'ner_only'.",
    )
    mode: str = Field(
        default="redact",
        description="Anonymisation mode: 'redact' or 'pseudonymise'.",
    )
    regex_detections: int = Field(
        default=0, ge=0, description="Entities detected by regex engine.",
    )
    ner_detections: int = Field(
        default=0, ge=0, description="Entities detected by NER engine.",
    )
    boosted_detections: int = Field(
        default=0, ge=0,
        description="Entities whose confidence was boosted by corroboration.",
    )


# ── Request schemas ──────────────────────────────────────────────────


class AnonymiseTextRequest(BaseModel):
    """
    Request body for the text-anonymisation endpoint.

    Attributes:
        text: The raw text to anonymise.
        redaction_types: Optional subset of entity types to apply.
            When ``None``, all types are applied.
        include_report: Whether to include the detailed redaction report.
        mode: Anonymisation mode: ``redact`` (default) or ``pseudonymise``.
        strategy: Detection strategy: ``hybrid`` (default),
            ``regex_only``, or ``ner_only``.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "Patient Rajesh Kumar, Aadhaar 1234 5678 9012, DOB 15-03-1985.",
                "redaction_types": None,
                "include_report": True,
                "mode": "redact",
                "strategy": "hybrid",
            }
        }
    )

    text: str = Field(
        ...,
        min_length=1,
        max_length=500_000,
        description="Raw text to anonymise.",
    )
    redaction_types: Optional[list[RedactionType]] = Field(
        default=None,
        description="Subset of PII types to redact. None means all.",
    )
    include_report: bool = Field(
        default=True,
        description="Include the detailed redaction report in the response.",
    )
    mode: AnonymisationMode = Field(
        default=AnonymisationMode.REDACT,
        description="How to replace detected entities.",
    )
    strategy: DetectionStrategy = Field(
        default=DetectionStrategy.HYBRID,
        description="Which detection engine(s) to use.",
    )


# ── Response schemas ─────────────────────────────────────────────────


class AnonymiseTextResponse(BaseModel):
    """
    Response from the text-anonymisation endpoint.

    Attributes:
        anonymised_text: The text with all PII/PHI replaced.
        report: Optional detailed redaction report.
        request_id: Correlation ID for tracing.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "anonymised_text": "Patient [NAME], Aadhaar [AADHAAR], DOB [DOB].",
                "report": None,
                "request_id": "req-abc123",
            }
        }
    )

    anonymised_text: str = Field(
        ..., description="Text with PII/PHI replaced by redaction tokens or pseudonyms."
    )
    report: Optional[RedactionReport] = Field(
        default=None,
        description="Detailed redaction report, if requested.",
    )
    request_id: Optional[str] = Field(
        default=None, description="Request correlation ID."
    )


class AnonymiseDocumentResponse(BaseModel):
    """
    Response from the document-anonymisation endpoint.

    Documents are processed asynchronously. This response returns a
    ``task_id`` that can be polled for status and a ``document_id`` to
    retrieve the anonymised output once complete.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "task_id": "task-550e8400-e29b-41d4-a716-446655440000",
                "document_id": "doc-550e8400-e29b-41d4-a716-446655440001",
                "filename": "patient_record.pdf",
                "content_type": "application/pdf",
                "file_size_bytes": 204800,
                "status": "pending",
                "message": "Document accepted for anonymisation.",
                "created_at": "2025-01-15T10:30:00Z",
            }
        }
    )

    task_id: str = Field(
        ..., description="Unique task identifier for polling."
    )
    document_id: str = Field(
        ..., description="Unique identifier for the anonymised document."
    )
    filename: str = Field(..., description="Original uploaded filename.")
    content_type: str = Field(
        ..., description="MIME type of the uploaded file."
    )
    file_size_bytes: int = Field(
        ..., ge=0, description="Uploaded file size in bytes."
    )
    status: TaskState = Field(
        default=TaskState.PENDING,
        description="Current processing status.",
    )
    message: str = Field(
        default="Document accepted for anonymisation.",
        description="Human-readable status message.",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Task creation timestamp.",
    )


class TaskStatus(BaseModel):
    """
    Status of an asynchronous anonymisation task.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "task_id": "task-550e8400-e29b-41d4-a716-446655440000",
                "document_id": "doc-550e8400-e29b-41d4-a716-446655440001",
                "status": "completed",
                "progress_percent": 100,
                "message": "Anonymisation completed successfully.",
                "error_detail": None,
                "report": None,
                "created_at": "2025-01-15T10:30:00Z",
                "completed_at": "2025-01-15T10:30:05Z",
                "download_url": None,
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
    report: Optional[RedactionReport] = Field(
        default=None,
        description="Redaction report (populated on completion).",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Task creation timestamp.",
    )
    completed_at: Optional[datetime] = Field(
        default=None, description="Task completion timestamp."
    )
    download_url: Optional[str] = Field(
        default=None,
        description="Presigned URL to download the anonymised document.",
    )
