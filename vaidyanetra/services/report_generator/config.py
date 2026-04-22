"""
Service-specific configuration for the Report Generator microservice.

Extends the shared VaidyaNetra :class:`Settings` with parameters that
control LLM model selection, template paths, PDF generation, and
report formatting behaviour.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from vaidyanetra.common.config import Settings


class ReportGeneratorSettings(Settings):
    """
    Configuration for the Report Generator service.

    Inherits all common platform settings (database, Redis, MinIO, JWT,
    logging, CORS) and adds report-generation-specific parameters.
    """

    model_config = SettingsConfigDict(
        env_prefix="VAIDYANETRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- LLaMA 3 (primary LLM) -----------------------------------------------

    REPORT_LLAMA_MODEL_NAME: str = Field(
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        description="HuggingFace model ID for LLaMA 3 report generation.",
    )
    REPORT_LLAMA_DEVICE: str = Field(
        default="auto",
        description="Device for LLaMA model: 'cpu', 'cuda', 'mps', or 'auto'.",
    )
    REPORT_LLAMA_MAX_NEW_TOKENS: int = Field(
        default=2048,
        ge=128,
        le=8192,
        description="Maximum new tokens for LLaMA generation.",
    )
    REPORT_LLAMA_TEMPERATURE: float = Field(
        default=0.3,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for LLaMA (lower = more deterministic).",
    )
    REPORT_LLAMA_ENABLED: bool = Field(
        default=True,
        description="Enable LLaMA 3 as the primary report generation model.",
    )

    # -- Flan-T5 (fallback LLM) -----------------------------------------------

    REPORT_FLAN_T5_MODEL_NAME: str = Field(
        default="google/flan-t5-large",
        description="HuggingFace model ID for Flan-T5 fallback.",
    )
    REPORT_FLAN_T5_DEVICE: str = Field(
        default="auto",
        description="Device for Flan-T5 model: 'cpu', 'cuda', 'mps', or 'auto'.",
    )
    REPORT_FLAN_T5_MAX_NEW_TOKENS: int = Field(
        default=1024,
        ge=128,
        le=4096,
        description="Maximum new tokens for Flan-T5 generation.",
    )

    # -- Report formatting -----------------------------------------------------

    REPORT_DEFAULT_LANGUAGE: str = Field(
        default="en",
        description="Default language for generated reports.",
    )
    REPORT_MINIO_PREFIX: str = Field(
        default="reports",
        description="MinIO key prefix for generated report outputs.",
    )
    REPORT_TTL_DAYS: int = Field(
        default=180,
        ge=1,
        description="Days to retain generated reports.",
    )

    # -- PDF generation --------------------------------------------------------

    REPORT_PDF_FONT_FAMILY: str = Field(
        default="Helvetica",
        description="Font family for PDF report generation.",
    )
    REPORT_PDF_FONT_SIZE: int = Field(
        default=11,
        ge=8,
        le=16,
        description="Base font size for PDF body text.",
    )
    REPORT_PDF_MARGIN_MM: int = Field(
        default=20,
        ge=10,
        le=40,
        description="Page margin in millimetres for PDF output.",
    )


def get_report_generator_settings() -> ReportGeneratorSettings:
    """
    Factory that returns a :class:`ReportGeneratorSettings` instance.

    Returns:
        A fully-validated settings object with report-generator-specific
        configuration loaded from the environment.
    """
    return ReportGeneratorSettings()
