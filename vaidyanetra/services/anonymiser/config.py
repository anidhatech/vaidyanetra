"""
Service-specific configuration for the Anonymiser microservice.

Extends the shared VaidyaNetra :class:`Settings` with parameters that
control anonymisation behaviour, NER model loading, pseudonymisation,
supported file formats, and batch processing limits.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from vaidyanetra.common.config import Settings


class AnonymiserSettings(Settings):
    """
    Configuration for the Anonymiser service.

    Inherits all common platform settings (database, Redis, MinIO, JWT,
    logging, CORS) and adds anonymiser-specific parameters.

    Attributes:
        ANONYMISER_BATCH_SIZE: Maximum number of documents that may be
            submitted in a single batch request.
        ANONYMISER_MAX_FILE_SIZE_MB: Maximum allowed upload size in
            megabytes.
        ANONYMISER_SUPPORTED_FORMATS: Comma-separated list of MIME types
            accepted for document anonymisation.
        ANONYMISER_REDACTION_MARKER_STYLE: Bracket style used for
            replacement tokens (e.g. ``"[AADHAAR]"``).
        ANONYMISER_STORE_ORIGINALS: Whether to retain the original
            (un-redacted) document in object storage.
        ANONYMISER_REPORT_TTL_DAYS: Number of days to retain
            de-identification reports before automatic purge.
        ANONYMISER_MINIO_PREFIX: Key prefix for anonymised documents
            stored in MinIO.
        ANONYMISER_WORKER_CONCURRENCY: Number of concurrent processing
            workers for background tasks.
        ANONYMISER_NER_ENABLED: Whether to load and use the ClinicalBERT
            NER model for entity detection.
        ANONYMISER_NER_CHECKPOINT: Path to the trained NER model
            checkpoint directory.
        ANONYMISER_NER_DEVICE: PyTorch device for NER inference.
        ANONYMISER_NER_BATCH_SIZE: Batch size for NER inference.
        ANONYMISER_NER_MIN_CONFIDENCE: Minimum softmax confidence
            threshold for accepting NER detections.
        ANONYMISER_OVERLAP_THRESHOLD: Minimum span overlap ratio to
            consider two detections as referring to the same entity.
        ANONYMISER_DEFAULT_MODE: Default anonymisation mode (redact
            or pseudonymise).
        ANONYMISER_DEFAULT_STRATEGY: Default detection strategy
            (hybrid, regex_only, or ner_only).
    """

    model_config = SettingsConfigDict(
        env_prefix="VAIDYANETRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Anonymiser-specific ──────────────────────────────────────────

    ANONYMISER_BATCH_SIZE: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Maximum documents per batch request.",
    )
    ANONYMISER_MAX_FILE_SIZE_MB: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Maximum upload file size in megabytes.",
    )
    ANONYMISER_SUPPORTED_FORMATS: str = Field(
        default=(
            "application/pdf,text/plain,text/csv,"
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
        description="Comma-separated MIME types accepted for upload.",
    )
    ANONYMISER_REDACTION_MARKER_STYLE: str = Field(
        default="bracket",
        description="Replacement-token style: 'bracket' for [TYPE].",
    )
    ANONYMISER_STORE_ORIGINALS: bool = Field(
        default=False,
        description="Retain original un-redacted documents.",
    )
    ANONYMISER_REPORT_TTL_DAYS: int = Field(
        default=90,
        ge=1,
        description="Days to retain de-identification reports.",
    )
    ANONYMISER_MINIO_PREFIX: str = Field(
        default="anonymised",
        description="MinIO key prefix for anonymised outputs.",
    )
    ANONYMISER_WORKER_CONCURRENCY: int = Field(
        default=4,
        ge=1,
        le=32,
        description="Concurrent background-processing workers.",
    )

    # ── NER model settings ───────────────────────────────────────────

    ANONYMISER_NER_ENABLED: bool = Field(
        default=False,
        description=(
            "Enable ClinicalBERT NER model for entity detection. "
            "Requires a trained checkpoint and ML dependencies."
        ),
    )
    ANONYMISER_NER_CHECKPOINT: str = Field(
        default="ml/outputs/clinicalbert-ner-v1/best-model",
        description="Path to the trained NER model checkpoint directory.",
    )
    ANONYMISER_NER_DEVICE: str = Field(
        default="cpu",
        description="PyTorch device for NER inference ('cpu' or 'cuda:0').",
    )
    ANONYMISER_NER_BATCH_SIZE: int = Field(
        default=32,
        ge=1,
        le=256,
        description="Batch size for NER inference.",
    )
    ANONYMISER_NER_MIN_CONFIDENCE: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum softmax confidence to accept an NER detection.",
    )

    # ── Hybrid engine settings ───────────────────────────────────────

    ANONYMISER_OVERLAP_THRESHOLD: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum overlap ratio to consider two detections "
            "as referring to the same entity span."
        ),
    )

    # ── Default behaviour ────────────────────────────────────────────

    ANONYMISER_DEFAULT_MODE: str = Field(
        default="redact",
        description="Default anonymisation mode: 'redact' or 'pseudonymise'.",
    )
    ANONYMISER_DEFAULT_STRATEGY: str = Field(
        default="hybrid",
        description="Default detection strategy: 'hybrid', 'regex_only', or 'ner_only'.",
    )

    # ── Validators ───────────────────────────────────────────────────

    @field_validator("ANONYMISER_SUPPORTED_FORMATS", mode="before")
    @classmethod
    def _normalise_formats(cls, value: str) -> str:
        """Strip whitespace around each MIME type."""
        if isinstance(value, str):
            return ",".join(f.strip() for f in value.split(",") if f.strip())
        return value

    @field_validator("ANONYMISER_DEFAULT_MODE")
    @classmethod
    def _validate_mode(cls, value: str) -> str:
        """Ensure the default mode is valid."""
        allowed = {"redact", "pseudonymise"}
        if value not in allowed:
            raise ValueError(
                f"ANONYMISER_DEFAULT_MODE must be one of {allowed}, got '{value}'."
            )
        return value

    @field_validator("ANONYMISER_DEFAULT_STRATEGY")
    @classmethod
    def _validate_strategy(cls, value: str) -> str:
        """Ensure the default strategy is valid."""
        allowed = {"hybrid", "regex_only", "ner_only"}
        if value not in allowed:
            raise ValueError(
                f"ANONYMISER_DEFAULT_STRATEGY must be one of {allowed}, got '{value}'."
            )
        return value

    # ── Derived helpers ──────────────────────────────────────────────

    @property
    def supported_format_list(self) -> list[str]:
        """Return supported formats as a list of MIME-type strings."""
        return [
            f.strip()
            for f in self.ANONYMISER_SUPPORTED_FORMATS.split(",")
            if f.strip()
        ]

    @property
    def max_file_size_bytes(self) -> int:
        """Return the maximum upload size in bytes."""
        return self.ANONYMISER_MAX_FILE_SIZE_MB * 1024 * 1024


def get_anonymiser_settings() -> AnonymiserSettings:
    """
    Factory that returns an :class:`AnonymiserSettings` instance.

    Returns:
        A fully-validated settings object with anonymiser-specific
        configuration loaded from the environment.
    """
    return AnonymiserSettings()
