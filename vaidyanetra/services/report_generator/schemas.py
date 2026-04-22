"""
Pydantic v2 schemas for the Report Generator service.

Defines request/response models for structured regulatory report
generation from unstructured inspection notes.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# -- Enums -------------------------------------------------------------------


class ReportFormat(str, enum.Enum):
    """Supported output formats for generated reports."""

    JSON = "json"
    PDF = "pdf"
    BOTH = "both"


class SeverityLevel(str, enum.Enum):
    """Severity level for non-compliance observations."""

    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"
    OBSERVATION = "observation"


class ReportStatus(str, enum.Enum):
    """Status of a report generation task."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# -- Report section models ---------------------------------------------------


class Observation(BaseModel):
    """A single observation extracted from inspection notes."""

    model_config = ConfigDict(populate_by_name=True)

    observation_id: str = Field(
        ..., description="Unique identifier for this observation."
    )
    category: str = Field(
        ..., description="Category of the observation (e.g. hygiene, documentation)."
    )
    description: str = Field(
        ..., description="Detailed description of the observation."
    )
    location: Optional[str] = Field(
        default=None, description="Location or area where the observation was made."
    )
    evidence: Optional[str] = Field(
        default=None, description="Supporting evidence or reference from the notes."
    )


class NonCompliance(BaseModel):
    """A non-compliance finding with severity and regulatory reference."""

    model_config = ConfigDict(populate_by_name=True)

    finding_id: str = Field(
        ..., description="Unique identifier for this finding."
    )
    description: str = Field(
        ..., description="Description of the non-compliance."
    )
    severity: SeverityLevel = Field(
        ..., description="Severity level of the non-compliance."
    )
    regulation_reference: Optional[str] = Field(
        default=None,
        description="Reference to the applicable regulation or standard.",
    )
    evidence: Optional[str] = Field(
        default=None, description="Evidence supporting the finding."
    )
    required_action: Optional[str] = Field(
        default=None, description="Required corrective action."
    )


class Recommendation(BaseModel):
    """A recommendation for regulatory compliance improvement."""

    model_config = ConfigDict(populate_by_name=True)

    recommendation_id: str = Field(
        ..., description="Unique identifier for this recommendation."
    )
    description: str = Field(
        ..., description="Detailed recommendation."
    )
    priority: str = Field(
        default="medium",
        description="Priority level: high, medium, or low.",
    )
    timeline: Optional[str] = Field(
        default=None,
        description="Suggested timeline for implementation.",
    )
    related_finding_id: Optional[str] = Field(
        default=None,
        description="ID of the related non-compliance finding.",
    )


class ReportSummary(BaseModel):
    """Executive summary section of the regulatory report."""

    model_config = ConfigDict(populate_by_name=True)

    facility_name: Optional[str] = Field(
        default=None, description="Name of the inspected facility."
    )
    inspection_date: Optional[str] = Field(
        default=None, description="Date of the inspection."
    )
    inspector_name: Optional[str] = Field(
        default=None, description="Name of the inspector."
    )
    overall_assessment: str = Field(
        ..., description="High-level summary of the inspection findings."
    )
    total_observations: int = Field(
        default=0, description="Total number of observations."
    )
    total_non_compliances: int = Field(
        default=0, description="Total number of non-compliance findings."
    )
    critical_findings: int = Field(
        default=0, description="Number of critical-severity findings."
    )
    compliance_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Overall compliance score (0-100).",
    )


class StructuredReport(BaseModel):
    """Complete structured regulatory report."""

    model_config = ConfigDict(populate_by_name=True)

    report_id: str = Field(
        ..., description="Unique report identifier."
    )
    generated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp of report generation.",
    )
    summary: ReportSummary = Field(
        ..., description="Executive summary section."
    )
    observations: list[Observation] = Field(
        default_factory=list, description="List of observations."
    )
    non_compliances: list[NonCompliance] = Field(
        default_factory=list, description="List of non-compliance findings."
    )
    recommendations: list[Recommendation] = Field(
        default_factory=list, description="List of recommendations."
    )
    raw_notes: Optional[str] = Field(
        default=None, description="Original inspection notes for reference."
    )
    model_used: Optional[str] = Field(
        default=None, description="LLM model used for generation."
    )
    confidence_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence in the structured extraction (0-1).",
    )
    processing_time_ms: Optional[float] = Field(
        default=None, description="Processing time in milliseconds."
    )


# -- Request / Response models -----------------------------------------------


class GenerateReportRequest(BaseModel):
    """Request body for the report generation endpoint."""

    model_config = ConfigDict(populate_by_name=True)

    inspection_notes: str = Field(
        ...,
        min_length=50,
        description="Unstructured inspection notes to convert into a report.",
    )
    facility_name: Optional[str] = Field(
        default=None, description="Name of the inspected facility (if known)."
    )
    inspection_date: Optional[str] = Field(
        default=None, description="Date of the inspection (if known)."
    )
    inspector_name: Optional[str] = Field(
        default=None, description="Name of the inspector (if known)."
    )
    output_format: ReportFormat = Field(
        default=ReportFormat.JSON,
        description="Desired output format: json, pdf, or both.",
    )
    include_raw_notes: bool = Field(
        default=False,
        description="Include original notes in the report output.",
    )
    language: str = Field(
        default="en",
        description="Language for the generated report.",
    )


class GenerateReportResponse(BaseModel):
    """Response from the report generation endpoint."""

    model_config = ConfigDict(populate_by_name=True)

    report: StructuredReport = Field(
        ..., description="The generated structured report."
    )
    pdf_url: Optional[str] = Field(
        default=None,
        description="MinIO URL for the generated PDF (if requested).",
    )
    request_id: Optional[str] = Field(
        default=None, description="Request correlation ID."
    )


class ReportTaskResponse(BaseModel):
    """Response for async report generation task submission."""

    model_config = ConfigDict(populate_by_name=True)

    task_id: str = Field(..., description="Unique task identifier.")
    status: ReportStatus = Field(..., description="Current task status.")
    message: str = Field(..., description="Status message.")
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Task creation timestamp.",
    )
