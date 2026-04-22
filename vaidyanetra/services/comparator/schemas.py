"""
Pydantic v2 request and response schemas for the Comparator service.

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


class ChangeType(str, enum.Enum):
    """
    Classification of a single diff entry.

    Attributes:
        ADDED: Line exists only in the target document.
        REMOVED: Line exists only in the source document.
        MODIFIED: Line exists in both but differs; similarity is above
            the configured threshold.
        UNCHANGED: Line is identical in both documents (context line).
    """

    ADDED = "added"
    REMOVED = "removed"
    MODIFIED = "modified"
    UNCHANGED = "unchanged"


class TaskState(str, enum.Enum):
    """
    Processing states for a comparison task.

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


# -- Diff entry -------------------------------------------------------------


class DiffEntry(BaseModel):
    """
    A single change entry within a comparison report.

    Attributes:
        change_type: Classification of the change.
        section: Optional section heading where the change occurs.
        line_number_source: Line number in the source document.
        line_number_target: Line number in the target document.
        source_text: Text from the source document (for REMOVED and
            MODIFIED entries).
        target_text: Text from the target document (for ADDED and
            MODIFIED entries).
        similarity_score: Similarity ratio between source and target
            text (0.0--1.0). Only meaningful for MODIFIED entries.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "change_type": "modified",
                "section": "Diagnosis",
                "line_number_source": 12,
                "line_number_target": 14,
                "source_text": "Patient diagnosed with Type-2 Diabetes.",
                "target_text": "Patient diagnosed with Type-2 Diabetes Mellitus.",
                "similarity_score": 0.92,
            }
        }
    )

    change_type: ChangeType = Field(
        ..., description="Classification of the change."
    )
    section: Optional[str] = Field(
        default=None,
        description="Section heading where the change occurs.",
    )
    line_number_source: Optional[int] = Field(
        default=None,
        ge=1,
        description="Line number in the source document.",
    )
    line_number_target: Optional[int] = Field(
        default=None,
        ge=1,
        description="Line number in the target document.",
    )
    source_text: Optional[str] = Field(
        default=None,
        description="Text from the source document.",
    )
    target_text: Optional[str] = Field(
        default=None,
        description="Text from the target document.",
    )
    similarity_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Similarity ratio between source and target text.",
    )


# -- Comparison report ------------------------------------------------------


class ComparisonReport(BaseModel):
    """
    Summary report of all changes found between two documents.

    Attributes:
        source_document_id: Identifier of the source (baseline) document.
        target_document_id: Identifier of the target (revised) document.
        total_changes: Total number of change entries (excluding
            unchanged context lines).
        additions: Number of lines present only in the target.
        deletions: Number of lines present only in the source.
        modifications: Number of lines modified between documents.
        similarity_score: Overall document-level similarity ratio
            (0.0--1.0).
        entries: Ordered list of diff entries.
        processing_time_ms: Time taken to process in milliseconds.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "source_document_id": "doc-source-001",
                "target_document_id": "doc-target-001",
                "total_changes": 15,
                "additions": 5,
                "deletions": 3,
                "modifications": 7,
                "similarity_score": 0.82,
                "entries": [],
                "processing_time_ms": 42.3,
            }
        }
    )

    source_document_id: str = Field(
        default="",
        description="Identifier of the source (baseline) document.",
    )
    target_document_id: str = Field(
        default="",
        description="Identifier of the target (revised) document.",
    )
    total_changes: int = Field(
        ..., ge=0, description="Total number of change entries."
    )
    additions: int = Field(
        default=0, ge=0, description="Number of added lines."
    )
    deletions: int = Field(
        default=0, ge=0, description="Number of deleted lines."
    )
    modifications: int = Field(
        default=0, ge=0, description="Number of modified lines."
    )
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Overall document similarity ratio (0.0--1.0).",
    )
    entries: list[DiffEntry] = Field(
        default_factory=list,
        description="Ordered list of diff entries.",
    )
    processing_time_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Processing duration in milliseconds.",
    )


# -- ML comparison schemas --------------------------------------------------


class TokenDiff(BaseModel):
    """Token-level diff within a modified sentence."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "token": "Mellitus",
                "operation": "insert",
                "position": 5,
            }
        }
    )

    token: str = Field(..., description="The token text.")
    operation: str = Field(
        ..., description="Diff operation: 'equal', 'insert', 'delete', 'replace'.",
    )
    position: int = Field(
        default=0, ge=0,
        description="Token position in the sequence.",
    )
    old_token: Optional[str] = Field(
        default=None,
        description="Original token (for 'replace' operations).",
    )


class SentenceAlignment(BaseModel):
    """Alignment between a source and target sentence with semantic scoring."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "source_index": 3,
                "target_index": 4,
                "source_text": "Patient diagnosed with Type-2 Diabetes.",
                "target_text": "Patient diagnosed with Type-2 Diabetes Mellitus.",
                "change_type": "modified",
                "semantic_similarity": 0.94,
                "cross_encoder_score": 0.91,
                "token_diffs": [],
                "section": "Diagnosis",
                "significance_score": 0.35,
            }
        }
    )

    source_index: Optional[int] = Field(
        default=None, description="Sentence index in source document.",
    )
    target_index: Optional[int] = Field(
        default=None, description="Sentence index in target document.",
    )
    source_text: Optional[str] = Field(
        default=None, description="Source sentence text.",
    )
    target_text: Optional[str] = Field(
        default=None, description="Target sentence text.",
    )
    change_type: ChangeType = Field(
        ..., description="Classification: added, removed, modified, unchanged.",
    )
    semantic_similarity: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Cosine similarity from sentence embeddings.",
    )
    cross_encoder_score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Cross-encoder similarity (for critical sections).",
    )
    token_diffs: list[TokenDiff] = Field(
        default_factory=list,
        description="Token-level Levenshtein diff (for modified sentences).",
    )
    section: Optional[str] = Field(
        default=None, description="Section heading where this alignment occurs.",
    )
    significance_score: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="How significant this change is (0.0 = trivial, 1.0 = critical).",
    )


class SectionDiff(BaseModel):
    """Diff summary for a specific document section."""

    section_name: str = Field(..., description="Section heading.")
    change_count: int = Field(default=0, ge=0, description="Number of changes.")
    additions: int = Field(default=0, ge=0)
    deletions: int = Field(default=0, ge=0)
    modifications: int = Field(default=0, ge=0)
    avg_significance: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Average significance of changes in this section.",
    )
    is_critical: bool = Field(
        default=False,
        description="Whether this section contains high-significance changes.",
    )


class DeepCompareRequest(BaseModel):
    """Request body for the ML-powered deep comparison endpoint."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "source_text": "The patient was diagnosed with...",
                "target_text": "The patient has been diagnosed with...",
                "use_cross_encoder": True,
                "compute_token_diffs": True,
                "context_sentences": 2,
            }
        }
    )

    source_text: str = Field(
        ..., min_length=1, max_length=5_000_000,
        description="Baseline document text.",
    )
    target_text: str = Field(
        ..., min_length=1, max_length=5_000_000,
        description="Revised document text.",
    )
    use_cross_encoder: bool = Field(
        default=True,
        description="Use cross-encoder for high-accuracy similarity on critical sections.",
    )
    compute_token_diffs: bool = Field(
        default=True,
        description="Compute token-level Levenshtein diffs for modified sentences.",
    )
    context_sentences: int = Field(
        default=2, ge=0, le=20,
        description="Number of unchanged context sentences around each change.",
    )
    source_document_id: str = Field(
        default="", description="Optional source document identifier.",
    )
    target_document_id: str = Field(
        default="", description="Optional target document identifier.",
    )


class DeepCompareResponse(BaseModel):
    """Response from the ML-powered deep comparison endpoint."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "alignments": [],
                "section_diffs": [],
                "summary": {
                    "total_changes": 12,
                    "additions": 3,
                    "deletions": 2,
                    "modifications": 7,
                    "overall_similarity": 0.87,
                    "avg_significance": 0.42,
                    "critical_changes": 2,
                },
                "highlighted_source": "",
                "highlighted_target": "",
                "processing_time_ms": 1850.5,
                "request_id": "req-abc123",
            }
        }
    )

    alignments: list[SentenceAlignment] = Field(
        default_factory=list,
        description="Sentence-level alignments with semantic scores.",
    )
    section_diffs: list[SectionDiff] = Field(
        default_factory=list,
        description="Per-section diff summaries.",
    )
    summary: dict = Field(
        default_factory=dict,
        description="Aggregate change statistics.",
    )
    highlighted_source: str = Field(
        default="",
        description="Source text with inline change markers.",
    )
    highlighted_target: str = Field(
        default="",
        description="Target text with inline change markers.",
    )
    processing_time_ms: float = Field(
        default=0.0, ge=0.0,
        description="Total processing time in milliseconds.",
    )
    request_id: Optional[str] = Field(
        default=None, description="Request correlation ID.",
    )


# -- Request schemas --------------------------------------------------------


class CompareTextRequest(BaseModel):
    """
    Request body for the synchronous text-comparison endpoint.

    Attributes:
        source_text: The baseline text to compare from.
        target_text: The revised text to compare against.
        context_lines: Number of unchanged context lines around each
            change. Overrides the server default when provided.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "source_text": (
                    "Patient Name: Rajesh Kumar\n"
                    "Diagnosis: Type-2 Diabetes\n"
                    "Treatment: Metformin 500mg BD"
                ),
                "target_text": (
                    "Patient Name: Rajesh Kumar\n"
                    "Diagnosis: Type-2 Diabetes Mellitus\n"
                    "Treatment: Metformin 500mg BD\n"
                    "Follow-up: 3 months"
                ),
                "context_lines": 3,
            }
        }
    )

    source_text: str = Field(
        ...,
        min_length=1,
        max_length=500_000,
        description="Baseline text to compare from.",
    )
    target_text: str = Field(
        ...,
        min_length=1,
        max_length=500_000,
        description="Revised text to compare against.",
    )
    context_lines: Optional[int] = Field(
        default=None,
        ge=0,
        le=50,
        description=(
            "Number of unchanged context lines around each change. "
            "Defaults to the server-configured value when omitted."
        ),
    )


class CompareTextResponse(BaseModel):
    """
    Response from the synchronous text-comparison endpoint.

    Attributes:
        report: The full comparison report.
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

    report: ComparisonReport = Field(
        ..., description="Full comparison report."
    )
    request_id: Optional[str] = Field(
        default=None, description="Request correlation ID."
    )


class CompareDocumentsRequest(BaseModel):
    """
    Request body for the asynchronous document-comparison endpoint.

    Attributes:
        source_document_id: Identifier of the source document in MinIO.
        target_document_id: Identifier of the target document in MinIO.
        context_lines: Number of unchanged context lines around each
            change. Overrides the server default when provided.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "source_document_id": "doc-source-001",
                "target_document_id": "doc-target-001",
                "context_lines": 3,
            }
        }
    )

    source_document_id: str = Field(
        ...,
        min_length=1,
        description="Identifier of the source document in MinIO.",
    )
    target_document_id: str = Field(
        ...,
        min_length=1,
        description="Identifier of the target document in MinIO.",
    )
    context_lines: Optional[int] = Field(
        default=None,
        ge=0,
        le=50,
        description=(
            "Number of unchanged context lines around each change. "
            "Defaults to the server-configured value when omitted."
        ),
    )


class CompareDocumentsResponse(BaseModel):
    """
    Response from the asynchronous document-comparison endpoint.

    Documents are processed asynchronously. This response returns a
    ``task_id`` that can be polled for status.

    Attributes:
        task_id: Unique identifier for the background processing task.
        source_document_id: Source document identifier.
        target_document_id: Target document identifier.
        status: Initial task status (always ``pending``).
        message: Human-readable status message.
        created_at: Timestamp when the task was created.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "task_id": "task-550e8400-e29b-41d4-a716-446655440000",
                "source_document_id": "doc-source-001",
                "target_document_id": "doc-target-001",
                "status": "pending",
                "message": "Documents accepted for comparison.",
                "created_at": "2025-01-15T10:30:00Z",
            }
        }
    )

    task_id: str = Field(
        ..., description="Unique task identifier for polling."
    )
    source_document_id: str = Field(
        ..., description="Source document identifier."
    )
    target_document_id: str = Field(
        ..., description="Target document identifier."
    )
    status: TaskState = Field(
        default=TaskState.PENDING,
        description="Current processing status.",
    )
    message: str = Field(
        default="Documents accepted for comparison.",
        description="Human-readable status message.",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Task creation timestamp.",
    )


class TaskStatus(BaseModel):
    """
    Status of an asynchronous comparison task.

    Attributes:
        task_id: Unique identifier for the task.
        status: Current processing state.
        progress_percent: Estimated completion percentage.
        message: Human-readable status message.
        error_detail: Error description if the task failed.
        report: Comparison report, available once processing completes.
        created_at: Task creation timestamp.
        completed_at: Task completion timestamp (``None`` if still
            running).
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "task_id": "task-550e8400-e29b-41d4-a716-446655440000",
                "status": "completed",
                "progress_percent": 100,
                "message": "Comparison completed successfully.",
                "error_detail": None,
                "report": None,
                "created_at": "2025-01-15T10:30:00Z",
                "completed_at": "2025-01-15T10:30:05Z",
            }
        }
    )

    task_id: str = Field(..., description="Unique task identifier.")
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
    report: Optional[ComparisonReport] = Field(
        default=None,
        description="Comparison report (populated on completion).",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Task creation timestamp.",
    )
    completed_at: Optional[datetime] = Field(
        default=None, description="Task completion timestamp."
    )
