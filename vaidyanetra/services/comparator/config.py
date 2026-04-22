"""
Service-specific configuration for the Comparator microservice.

Extends the shared VaidyaNetra :class:`Settings` with parameters that
control comparison behaviour, supported file formats, similarity
thresholds, and report retention.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from vaidyanetra.common.config import Settings


class ComparatorSettings(Settings):
    """
    Configuration for the Comparator service.

    Inherits all common platform settings (database, Redis, MinIO, JWT,
    logging, CORS) and adds comparator-specific parameters.

    Attributes:
        COMPARATOR_MAX_FILE_SIZE_MB: Maximum allowed upload size in
            megabytes for each document being compared.
        COMPARATOR_SUPPORTED_FORMATS: Comma-separated list of MIME types
            accepted for document comparison.
        COMPARATOR_SIMILARITY_THRESHOLD: Minimum ratio (0.0--1.0) for
            two lines to be considered a fuzzy match rather than an
            independent addition/deletion pair.
        COMPARATOR_CONTEXT_LINES: Number of unchanged context lines to
            include around each change in the diff output.
        COMPARATOR_MINIO_PREFIX: Key prefix for comparison reports
            stored in MinIO.
        COMPARATOR_REPORT_TTL_DAYS: Number of days to retain comparison
            reports before automatic purge.
    """

    model_config = SettingsConfigDict(
        env_prefix="VAIDYANETRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- Comparator-specific ------------------------------------------------

    COMPARATOR_MAX_FILE_SIZE_MB: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Maximum upload file size in megabytes.",
    )
    COMPARATOR_SUPPORTED_FORMATS: str = Field(
        default="application/pdf,text/plain,text/csv",
        description="Comma-separated MIME types accepted for upload.",
    )
    COMPARATOR_SIMILARITY_THRESHOLD: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum SequenceMatcher ratio for two lines to be "
            "classified as a modification rather than separate "
            "addition and deletion."
        ),
    )
    COMPARATOR_CONTEXT_LINES: int = Field(
        default=3,
        ge=0,
        le=50,
        description=(
            "Number of unchanged context lines surrounding each "
            "change in the diff output."
        ),
    )
    COMPARATOR_MINIO_PREFIX: str = Field(
        default="comparisons",
        description="MinIO key prefix for comparison report outputs.",
    )
    COMPARATOR_REPORT_TTL_DAYS: int = Field(
        default=90,
        ge=1,
        description="Days to retain comparison reports.",
    )

    # -- Sentence Transformer (semantic alignment) ---------------------------

    COMPARATOR_EMBEDDING_MODEL_NAME: str = Field(
        default="sentence-transformers/all-mpnet-base-v2",
        description=(
            "HuggingFace model ID for sentence embeddings. "
            "MPNet recommended for accuracy; MiniLM for speed."
        ),
    )
    COMPARATOR_EMBEDDING_DEVICE: str = Field(
        default="auto",
        description="Device for embedding model: 'cpu', 'cuda', 'mps', or 'auto'.",
    )
    COMPARATOR_SEMANTIC_SIMILARITY_THRESHOLD: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description=(
            "Cosine similarity threshold for sentence alignment. "
            "Sentences above this are considered semantic matches."
        ),
    )

    # -- Cross-encoder (high-accuracy similarity for critical sections) ------

    COMPARATOR_CROSS_ENCODER_MODEL_NAME: str = Field(
        default="cross-encoder/stsb-distilroberta-base",
        description="HuggingFace cross-encoder model for high-accuracy similarity.",
    )
    COMPARATOR_CROSS_ENCODER_ENABLED: bool = Field(
        default=True,
        description="Enable cross-encoder reranking for critical section diffs.",
    )
    COMPARATOR_CROSS_ENCODER_THRESHOLD: float = Field(
        default=0.80,
        ge=0.0,
        le=1.0,
        description=(
            "Cross-encoder similarity threshold above which two "
            "sentences are considered semantically equivalent."
        ),
    )

    # -- Token-level diff (Levenshtein) --------------------------------------

    COMPARATOR_TOKEN_DIFF_ENABLED: bool = Field(
        default=True,
        description="Compute token-level Levenshtein diff for modified sentences.",
    )

    # -- Change significance scoring -----------------------------------------

    COMPARATOR_SIGNIFICANCE_WEIGHTS: str = Field(
        default="semantic:0.4,structural:0.3,regulatory:0.3",
        description=(
            "Comma-separated weight assignments for significance score "
            "components (semantic, structural, regulatory)."
        ),
    )

    # -- Validators ---------------------------------------------------------

    @field_validator("COMPARATOR_SUPPORTED_FORMATS", mode="before")
    @classmethod
    def _normalise_formats(cls, value: str) -> str:
        """Strip whitespace around each MIME type."""
        if isinstance(value, str):
            return ",".join(f.strip() for f in value.split(",") if f.strip())
        return value

    # -- Derived helpers ----------------------------------------------------

    @property
    def supported_format_list(self) -> list[str]:
        """Return supported formats as a list of MIME-type strings."""
        return [
            f.strip()
            for f in self.COMPARATOR_SUPPORTED_FORMATS.split(",")
            if f.strip()
        ]

    @property
    def max_file_size_bytes(self) -> int:
        """Return the maximum upload size in bytes."""
        return self.COMPARATOR_MAX_FILE_SIZE_MB * 1024 * 1024


def get_comparator_settings() -> ComparatorSettings:
    """
    Factory that returns a :class:`ComparatorSettings` instance.

    Returns:
        A fully-validated settings object with comparator-specific
        configuration loaded from the environment.
    """
    return ComparatorSettings()
