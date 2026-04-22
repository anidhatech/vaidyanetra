"""
Service-specific configuration for the Validator microservice.

Extends the shared VaidyaNetra :class:`Settings` with parameters that
control validation behaviour, supported file formats, rule severity
thresholds, and report retention.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from vaidyanetra.common.config import Settings


class ValidatorSettings(Settings):
    """
    Configuration for the Validator service.

    Inherits all common platform settings (database, Redis, MinIO, JWT,
    logging, CORS) and adds validator-specific parameters.

    Attributes:
        VALIDATOR_MAX_FILE_SIZE_MB: Maximum allowed upload size in
            megabytes.
        VALIDATOR_SUPPORTED_FORMATS: Comma-separated list of MIME types
            accepted for document validation.
        VALIDATOR_RULES_PATH: Filesystem path to an optional external
            rules configuration file.
        VALIDATOR_SEVERITY_THRESHOLD: Minimum severity level for a
            finding to be included in reports (INFO, WARNING, ERROR,
            CRITICAL).
        VALIDATOR_MINIO_PREFIX: Key prefix for validation reports
            stored in MinIO.
        VALIDATOR_REPORT_TTL_DAYS: Number of days to retain validation
            reports before automatic purge.
    """

    model_config = SettingsConfigDict(
        env_prefix="VAIDYANETRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- Validator-specific -------------------------------------------------

    VALIDATOR_MAX_FILE_SIZE_MB: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Maximum upload file size in megabytes.",
    )
    VALIDATOR_SUPPORTED_FORMATS: str = Field(
        default="application/pdf,text/plain,text/csv",
        description="Comma-separated MIME types accepted for upload.",
    )
    VALIDATOR_RULES_PATH: str = Field(
        default="",
        description=(
            "Filesystem path to an external JSON/YAML rules configuration. "
            "When empty the built-in rule set is used."
        ),
    )
    VALIDATOR_SEVERITY_THRESHOLD: str = Field(
        default="INFO",
        description=(
            "Minimum severity for a finding to appear in the report. "
            "One of INFO, WARNING, ERROR, CRITICAL."
        ),
    )
    VALIDATOR_MINIO_PREFIX: str = Field(
        default="validation-reports",
        description="MinIO key prefix for validation report outputs.",
    )
    VALIDATOR_REPORT_TTL_DAYS: int = Field(
        default=90,
        ge=1,
        description="Days to retain validation reports.",
    )

    # -- DeBERTa SAE classification ------------------------------------------

    VALIDATOR_SAE_MODEL_NAME: str = Field(
        default="microsoft/deberta-v3-base",
        description=(
            "HuggingFace model ID for DeBERTa fine-tuned for SAE severity "
            "classification. Expected labels: non_serious, serious, fatal."
        ),
    )
    VALIDATOR_SAE_DEVICE: str = Field(
        default="auto",
        description="Device for SAE classifier: 'cpu', 'cuda', 'mps', or 'auto'.",
    )
    VALIDATOR_SAE_CONFIDENCE_THRESHOLD: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence to accept a SAE classification.",
    )

    # -- Sentence embedding (duplicate detection) ----------------------------

    VALIDATOR_EMBEDDING_MODEL_NAME: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace model ID for sentence embeddings.",
    )
    VALIDATOR_DUPLICATE_SIMILARITY_THRESHOLD: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description=(
            "Cosine similarity threshold above which two entries are "
            "flagged as potential duplicates."
        ),
    )

    # -- XGBoost validation scoring ------------------------------------------

    VALIDATOR_XGBOOST_MODEL_PATH: str = Field(
        default="",
        description=(
            "Path to a pre-trained XGBoost model for completeness scoring. "
            "When empty, a built-in heuristic model is used."
        ),
    )
    VALIDATOR_SHAP_ENABLED: bool = Field(
        default=True,
        description="Generate SHAP explanations for XGBoost validation scores.",
    )
    VALIDATOR_SHAP_MAX_FEATURES: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of top SHAP features to return.",
    )

    # -- Completeness schema -------------------------------------------------

    VALIDATOR_SCHEMA_PATH: str = Field(
        default="",
        description=(
            "Path to a JSON schema defining required/optional fields for "
            "regulatory submissions. Uses built-in schema when empty."
        ),
    )

    # -- Validators ---------------------------------------------------------

    @field_validator("VALIDATOR_SUPPORTED_FORMATS", mode="before")
    @classmethod
    def _normalise_formats(cls, value: str) -> str:
        """Strip whitespace around each MIME type."""
        if isinstance(value, str):
            return ",".join(f.strip() for f in value.split(",") if f.strip())
        return value

    @field_validator("VALIDATOR_SEVERITY_THRESHOLD", mode="before")
    @classmethod
    def _normalise_severity(cls, value: str) -> str:
        """Normalise severity threshold to uppercase."""
        if isinstance(value, str):
            normalised = value.strip().upper()
            valid = {"INFO", "WARNING", "ERROR", "CRITICAL"}
            if normalised not in valid:
                raise ValueError(
                    f"VALIDATOR_SEVERITY_THRESHOLD must be one of {valid}, "
                    f"got '{value}'."
                )
            return normalised
        return value

    # -- Derived helpers ----------------------------------------------------

    @property
    def supported_format_list(self) -> list[str]:
        """Return supported formats as a list of MIME-type strings."""
        return [
            f.strip()
            for f in self.VALIDATOR_SUPPORTED_FORMATS.split(",")
            if f.strip()
        ]

    @property
    def max_file_size_bytes(self) -> int:
        """Return the maximum upload size in bytes."""
        return self.VALIDATOR_MAX_FILE_SIZE_MB * 1024 * 1024


def get_validator_settings() -> ValidatorSettings:
    """
    Factory that returns a :class:`ValidatorSettings` instance.

    Returns:
        A fully-validated settings object with validator-specific
        configuration loaded from the environment.
    """
    return ValidatorSettings()
