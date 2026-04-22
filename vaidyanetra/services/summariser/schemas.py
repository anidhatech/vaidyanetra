"""
Pydantic v2 request and response schemas for the Summariser service.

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


class TaskState(str, enum.Enum):
    """
    Processing states for a summarisation task.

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


class SummaryMode(str, enum.Enum):
    """
    Summarisation algorithm to use.

    Attributes:
        EXTRACTIVE: TF-IDF-based sentence scoring (no external dependency).
        LLM: Use configured LLM provider for abstractive summarisation.
        BIGBIRD: BigBird-PEGASUS long-context abstractive summarisation.
        BIGBIRD_LLAMA: BigBird-PEGASUS with LLaMA 3 refinement layer.
    """

    EXTRACTIVE = "extractive"
    LLM = "llm"
    BIGBIRD = "bigbird"
    BIGBIRD_LLAMA = "bigbird_llama"


# -- Result schemas ---------------------------------------------------------


class SummaryResult(BaseModel):
    """
    Structured summary output containing the summary text and
    extracted metadata from the source document.

    Attributes:
        summary_text: The generated summary text.
        key_findings: List of key findings extracted from the document.
        recommendations: List of recommendations identified in the document.
        regulatory_refs: List of regulatory references (act names, section
            numbers, notification IDs) found in the document.
        dates_deadlines: List of dates and deadlines mentioned in the
            document.
        word_count: Word count of the generated summary.
        original_word_count: Word count of the original input text.
        compression_ratio: Ratio of summary length to original length
            (0.0 -- 1.0).
        sentence_count: Number of sentences selected for the summary.
        processing_time_ms: Time taken to generate the summary in
            milliseconds.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "summary_text": (
                    "The notification mandates all clinical establishments "
                    "to implement electronic health records by March 2026."
                ),
                "key_findings": [
                    "EHR implementation deadline set for March 2026",
                    "Applies to all NABH-accredited hospitals",
                ],
                "recommendations": [
                    "Hospitals should begin vendor evaluation immediately",
                ],
                "regulatory_refs": [
                    "Clinical Establishments Act, 2010 Section 12(1)(a)",
                    "DISHA Bill 2018",
                ],
                "dates_deadlines": [
                    "31 March 2026 -- EHR implementation deadline",
                ],
                "word_count": 42,
                "original_word_count": 850,
                "compression_ratio": 0.049,
                "sentence_count": 3,
                "processing_time_ms": 15.7,
            }
        }
    )

    summary_text: str = Field(
        ..., description="The generated summary text."
    )
    key_findings: list[str] = Field(
        default_factory=list,
        description="Key findings extracted from the document.",
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Recommendations identified in the document.",
    )
    regulatory_refs: list[str] = Field(
        default_factory=list,
        description="Regulatory references found in the document.",
    )
    dates_deadlines: list[str] = Field(
        default_factory=list,
        description="Dates and deadlines mentioned in the document.",
    )
    word_count: int = Field(
        ..., ge=0, description="Word count of the summary."
    )
    original_word_count: int = Field(
        ..., ge=0, description="Word count of the original text."
    )
    compression_ratio: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Summary-to-original length ratio (0.0 -- 1.0).",
    )
    sentence_count: int = Field(
        ..., ge=0, description="Number of sentences in the summary."
    )
    processing_time_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Processing duration in milliseconds.",
    )


# -- Section-wise and ML pipeline schemas -----------------------------------


class SectionSummary(BaseModel):
    """Summary of a single document section or chunk."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "section_id": 1,
                "section_title": "Regulatory Framework",
                "summary_text": "The act mandates all clinical establishments...",
                "word_count": 35,
                "source_char_range": [0, 4096],
            }
        }
    )

    section_id: int = Field(..., description="Sequential section/chunk index.")
    section_title: str = Field(
        default="",
        description="Detected or inferred section heading (empty if none found).",
    )
    summary_text: str = Field(..., description="Summary of this section.")
    word_count: int = Field(default=0, ge=0, description="Word count of section summary.")
    source_char_range: list[int] = Field(
        default_factory=list,
        description="[start, end] character offsets in the original document.",
    )


class ConsistencyScore(BaseModel):
    """Factual consistency assessment between source and summary."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "overall_score": 0.87,
                "entailment_ratio": 0.91,
                "contradiction_ratio": 0.03,
                "neutral_ratio": 0.06,
                "num_claims_checked": 12,
            }
        }
    )

    overall_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="Overall factual consistency score (0.0 -- 1.0).",
    )
    entailment_ratio: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Fraction of summary claims entailed by the source.",
    )
    contradiction_ratio: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Fraction of summary claims contradicting the source.",
    )
    neutral_ratio: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Fraction of summary claims neither entailed nor contradicted.",
    )
    num_claims_checked: int = Field(
        default=0, ge=0,
        description="Number of claim-level checks performed.",
    )


class SummariseRequest(BaseModel):
    """Request body for the unified POST /summarise endpoint."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": (
                    "The Ministry of Health and Family Welfare hereby notifies "
                    "that all clinical establishments registered under the "
                    "Clinical Establishments Act 2010 shall implement electronic "
                    "health records by 31 March 2026..."
                ),
                "mode": "bigbird",
                "max_summary_length": 512,
                "include_section_summaries": True,
                "refine_with_llama": False,
                "language": "en",
            }
        }
    )

    text: str = Field(
        ...,
        min_length=1,
        max_length=5_000_000,
        description="Raw text to summarise. Supports 10K+ token documents.",
    )
    mode: SummaryMode = Field(
        default=SummaryMode.BIGBIRD,
        description="Summarisation pipeline to use.",
    )
    max_summary_length: Optional[int] = Field(
        default=None,
        ge=32,
        le=4096,
        description="Maximum tokens/words for the final summary.",
    )
    include_section_summaries: bool = Field(
        default=True,
        description="Return per-section/chunk summaries alongside the global summary.",
    )
    refine_with_llama: bool = Field(
        default=False,
        description="Apply LLaMA 3 refinement pass (if available).",
    )
    language: str = Field(
        default="en",
        min_length=2,
        max_length=5,
        description="ISO 639-1 language code of the input text.",
    )
    extract_metadata: bool = Field(
        default=True,
        description="Extract key findings, recommendations, regulatory refs, dates.",
    )


class SummariseResponse(BaseModel):
    """Response from the unified POST /summarise endpoint."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "summary": "The notification mandates all clinical establishments...",
                "key_insights": [
                    "EHR implementation deadline set for March 2026",
                    "Applies to all NABH-accredited hospitals",
                    "Non-compliance attracts penalties under Section 40",
                ],
                "confidence_score": 0.87,
                "section_summaries": [],
                "consistency": {
                    "overall_score": 0.87,
                    "entailment_ratio": 0.91,
                    "contradiction_ratio": 0.03,
                    "neutral_ratio": 0.06,
                    "num_claims_checked": 12,
                },
                "metadata": {
                    "mode_used": "bigbird",
                    "num_chunks": 3,
                    "original_length_chars": 15200,
                    "original_word_count": 2800,
                    "summary_word_count": 185,
                    "compression_ratio": 0.066,
                    "processing_time_ms": 4250.5,
                    "llama_refined": False,
                },
                "request_id": "req-abc123",
            }
        }
    )

    summary: str = Field(..., description="Final consolidated summary text.")
    key_insights: list[str] = Field(
        default_factory=list,
        description="Key insights distilled from the document.",
    )
    confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Overall confidence in summary quality (0.0 -- 1.0).",
    )
    section_summaries: list[SectionSummary] = Field(
        default_factory=list,
        description="Per-section/chunk summaries (when requested).",
    )
    consistency: Optional[ConsistencyScore] = Field(
        default=None,
        description="Factual consistency assessment (when enabled).",
    )
    metadata: dict = Field(
        default_factory=dict,
        description="Processing metadata (mode, chunks, timings, etc.).",
    )
    request_id: Optional[str] = Field(
        default=None, description="Request correlation ID.",
    )


# -- Request schemas --------------------------------------------------------


class SummariseTextRequest(BaseModel):
    """
    Request body for the text-summarisation endpoint.

    Attributes:
        text: The raw text to summarise.
        num_sentences: Number of sentences to include in the summary.
            Defaults to the service-configured value when ``None``.
        mode: Summarisation algorithm to use (extractive or LLM).
        language: ISO 639-1 language code of the input text.
        extract_metadata: Whether to extract key findings,
            recommendations, regulatory references, and dates.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": (
                    "The Ministry of Health and Family Welfare hereby "
                    "notifies that all clinical establishments registered "
                    "under the Clinical Establishments Act 2010 shall "
                    "implement electronic health records by 31 March 2026. "
                    "Hospitals accredited by NABH are required to comply "
                    "within the first phase. Non-compliance will attract "
                    "penalties under Section 40 of the Act."
                ),
                "num_sentences": 3,
                "mode": "extractive",
                "language": "en",
                "extract_metadata": True,
            }
        }
    )

    text: str = Field(
        ...,
        min_length=1,
        max_length=5_000_000,
        description="Raw text to summarise.",
    )
    num_sentences: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description=(
            "Number of sentences in the summary. Uses service default "
            "when not specified."
        ),
    )
    mode: SummaryMode = Field(
        default=SummaryMode.EXTRACTIVE,
        description="Summarisation algorithm to use.",
    )
    language: str = Field(
        default="en",
        min_length=2,
        max_length=5,
        description="ISO 639-1 language code of the input text.",
    )
    extract_metadata: bool = Field(
        default=True,
        description=(
            "Extract key findings, recommendations, regulatory "
            "references, and dates from the text."
        ),
    )


class SummariseDocumentRequest(BaseModel):
    """
    Request body for the document-summarisation endpoint.

    Submitted as query parameters alongside the ``document_id`` path
    parameter rather than as a JSON body.

    Attributes:
        num_sentences: Number of sentences to include in the summary.
        mode: Summarisation algorithm to use.
        language: ISO 639-1 language code of the document.
        extract_metadata: Whether to extract structured metadata.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "num_sentences": 5,
                "mode": "extractive",
                "language": "en",
                "extract_metadata": True,
            }
        }
    )

    num_sentences: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Number of sentences in the summary.",
    )
    mode: SummaryMode = Field(
        default=SummaryMode.EXTRACTIVE,
        description="Summarisation algorithm to use.",
    )
    language: str = Field(
        default="en",
        min_length=2,
        max_length=5,
        description="ISO 639-1 language code of the document.",
    )
    extract_metadata: bool = Field(
        default=True,
        description="Extract structured metadata from the document.",
    )


# -- Response schemas -------------------------------------------------------


class SummariseTextResponse(BaseModel):
    """
    Response from the text-summarisation endpoint.

    Attributes:
        result: The structured summary result.
        request_id: Correlation ID for tracing.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "result": {
                    "summary_text": "Summary of the input text.",
                    "key_findings": [],
                    "recommendations": [],
                    "regulatory_refs": [],
                    "dates_deadlines": [],
                    "word_count": 6,
                    "original_word_count": 120,
                    "compression_ratio": 0.05,
                    "sentence_count": 1,
                    "processing_time_ms": 8.3,
                },
                "request_id": "req-abc123",
            }
        }
    )

    result: SummaryResult = Field(
        ..., description="Structured summary result."
    )
    request_id: Optional[str] = Field(
        default=None, description="Request correlation ID."
    )


class SummariseDocumentResponse(BaseModel):
    """
    Response from the document-summarisation endpoint.

    Documents are processed asynchronously. This response returns a
    ``task_id`` that can be polled for status.

    Attributes:
        task_id: Unique identifier for the background processing task.
        document_id: Identifier of the source document being summarised.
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
                "message": "Document accepted for summarisation.",
                "created_at": "2025-01-15T10:30:00Z",
            }
        }
    )

    task_id: str = Field(
        ..., description="Unique task identifier for polling."
    )
    document_id: str = Field(
        ..., description="Identifier of the source document."
    )
    status: TaskState = Field(
        default=TaskState.PENDING,
        description="Current processing status.",
    )
    message: str = Field(
        default="Document accepted for summarisation.",
        description="Human-readable status message.",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Task creation timestamp.",
    )


class TaskStatus(BaseModel):
    """
    Status of an asynchronous summarisation task.

    Attributes:
        task_id: Unique identifier for the task.
        document_id: Associated document identifier.
        status: Current processing state.
        progress_percent: Estimated completion percentage.
        message: Human-readable status message.
        error_detail: Error description if the task failed.
        result: Summary result, available once processing completes.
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
                "message": "Summarisation completed successfully.",
                "error_detail": None,
                "result": None,
                "created_at": "2025-01-15T10:30:00Z",
                "completed_at": "2025-01-15T10:30:05Z",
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
    result: Optional[SummaryResult] = Field(
        default=None,
        description="Summary result (populated on completion).",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Task creation timestamp.",
    )
    completed_at: Optional[datetime] = Field(
        default=None, description="Task completion timestamp."
    )
