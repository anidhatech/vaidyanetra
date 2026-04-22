"""
Service-specific configuration for the Summariser microservice.

Extends the shared VaidyaNetra :class:`Settings` with parameters that
control summarisation behaviour, supported languages, input limits,
and optional LLM provider configuration for advanced summarisation.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from vaidyanetra.common.config import Settings


class SummariserSettings(Settings):
    """
    Configuration for the Summariser service.

    Inherits all common platform settings (database, Redis, MinIO, JWT,
    logging, CORS) and adds summariser-specific parameters.

    Attributes:
        SUMMARISER_MAX_INPUT_LENGTH: Maximum number of characters
            accepted in a single summarisation request.
        SUMMARISER_DEFAULT_SUMMARY_LENGTH: Default number of sentences
            to include in the extractive summary when the caller does
            not specify a value.
        SUMMARISER_SUPPORTED_LANGUAGES: Comma-separated list of
            ISO 639-1 language codes supported for summarisation.
        SUMMARISER_LLM_PROVIDER: LLM backend provider for advanced
            summarisation (e.g. ``"openai"``, ``"azure"``, ``"local"``).
            Set to ``"none"`` to disable LLM-based summarisation and
            rely exclusively on extractive TF-IDF scoring.
        SUMMARISER_LLM_MODEL: Model identifier passed to the LLM
            provider (e.g. ``"gpt-4o"``).
        SUMMARISER_LLM_API_KEY: API key for the configured LLM
            provider. Ignored when ``LLM_PROVIDER`` is ``"none"``.
        SUMMARISER_LLM_TEMPERATURE: Sampling temperature for LLM
            generation (0.0 -- 2.0).
        SUMMARISER_LLM_MAX_TOKENS: Maximum number of tokens the LLM
            may generate in a single response.
        SUMMARISER_MINIO_PREFIX: Key prefix for summary output
            documents stored in MinIO.
        SUMMARISER_CACHE_TTL_SECONDS: TTL in seconds for cached
            summary results in Redis.
    """

    model_config = SettingsConfigDict(
        env_prefix="VAIDYANETRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # -- Summariser-specific ------------------------------------------------

    SUMMARISER_MAX_INPUT_LENGTH: int = Field(
        default=500_000,
        ge=100,
        le=5_000_000,
        description="Maximum characters accepted per summarisation request.",
    )
    SUMMARISER_DEFAULT_SUMMARY_LENGTH: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Default number of sentences in the extractive summary.",
    )
    SUMMARISER_SUPPORTED_LANGUAGES: str = Field(
        default="en,hi",
        description=(
            "Comma-separated ISO 639-1 language codes supported for "
            "summarisation."
        ),
    )
    SUMMARISER_LLM_PROVIDER: str = Field(
        default="none",
        description=(
            "LLM provider for advanced summarisation. "
            "Set to 'none' to use extractive mode only."
        ),
    )
    SUMMARISER_LLM_MODEL: str = Field(
        default="gpt-4o",
        description="Model identifier for the configured LLM provider.",
    )
    SUMMARISER_LLM_API_KEY: str = Field(
        default="",
        description="API key for the LLM provider. Ignored when provider is 'none'.",
    )
    SUMMARISER_LLM_TEMPERATURE: float = Field(
        default=0.3,
        ge=0.0,
        le=2.0,
        description="LLM sampling temperature.",
    )
    SUMMARISER_LLM_MAX_TOKENS: int = Field(
        default=2048,
        ge=64,
        le=16384,
        description="Maximum tokens the LLM may generate per response.",
    )

    # -- BigBird-PEGASUS (core long-document summarisation model) -----------

    SUMMARISER_BIGBIRD_MODEL_NAME: str = Field(
        default="google/bigbird-pegasus-large-pubmed",
        description=(
            "HuggingFace model ID for BigBird-PEGASUS. Supports up to "
            "4096 tokens of input context for long regulatory documents."
        ),
    )
    SUMMARISER_BIGBIRD_DEVICE: str = Field(
        default="auto",
        description=(
            "Device for BigBird-PEGASUS inference: 'cpu', 'cuda', 'mps', "
            "or 'auto' (selects best available)."
        ),
    )
    SUMMARISER_BIGBIRD_MAX_INPUT_TOKENS: int = Field(
        default=4096,
        ge=512,
        le=16384,
        description="Maximum input tokens per chunk for BigBird-PEGASUS.",
    )
    SUMMARISER_BIGBIRD_MAX_OUTPUT_TOKENS: int = Field(
        default=512,
        ge=64,
        le=2048,
        description="Maximum output tokens for each chunk summary.",
    )
    SUMMARISER_BIGBIRD_NUM_BEAMS: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Beam search width for BigBird-PEGASUS decoding.",
    )
    SUMMARISER_BIGBIRD_LENGTH_PENALTY: float = Field(
        default=1.0,
        ge=0.1,
        le=5.0,
        description="Length penalty for BigBird-PEGASUS beam search.",
    )
    SUMMARISER_CHUNK_OVERLAP_TOKENS: int = Field(
        default=256,
        ge=0,
        le=1024,
        description="Overlap in tokens between consecutive document chunks.",
    )

    # -- LLaMA 3 (optional refinement layer) --------------------------------

    SUMMARISER_LLAMA_ENABLED: bool = Field(
        default=False,
        description=(
            "Enable LLaMA 3 refinement pass on BigBird-PEGASUS summaries. "
            "Requires a local model or API endpoint."
        ),
    )
    SUMMARISER_LLAMA_MODEL_NAME: str = Field(
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        description="HuggingFace model ID or local path for LLaMA 3.",
    )
    SUMMARISER_LLAMA_DEVICE: str = Field(
        default="auto",
        description="Device for LLaMA 3 inference: 'cpu', 'cuda', 'mps', or 'auto'.",
    )
    SUMMARISER_LLAMA_MAX_NEW_TOKENS: int = Field(
        default=1024,
        ge=64,
        le=4096,
        description="Maximum new tokens for LLaMA 3 refinement output.",
    )
    SUMMARISER_LLAMA_TEMPERATURE: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for LLaMA 3 refinement.",
    )

    # -- Factual consistency -------------------------------------------------

    SUMMARISER_CONSISTENCY_CHECK_ENABLED: bool = Field(
        default=True,
        description="Run NLI-based factual consistency scoring on summaries.",
    )
    SUMMARISER_NLI_MODEL_NAME: str = Field(
        default="cross-encoder/nli-deberta-v3-base",
        description="HuggingFace model ID for NLI-based consistency scoring.",
    )
    SUMMARISER_MINIO_PREFIX: str = Field(
        default="summaries",
        description="MinIO key prefix for summary output documents.",
    )
    SUMMARISER_CACHE_TTL_SECONDS: int = Field(
        default=3600,
        ge=60,
        le=86400,
        description="TTL in seconds for cached summary results in Redis.",
    )

    # -- Validators ---------------------------------------------------------

    @field_validator("SUMMARISER_SUPPORTED_LANGUAGES", mode="before")
    @classmethod
    def _normalise_languages(cls, value: str) -> str:
        """Strip whitespace around each language code."""
        if isinstance(value, str):
            return ",".join(
                lang.strip().lower()
                for lang in value.split(",")
                if lang.strip()
            )
        return value

    # -- Derived helpers ----------------------------------------------------

    @property
    def supported_language_list(self) -> list[str]:
        """Return supported languages as a list of ISO 639-1 codes."""
        return [
            lang.strip()
            for lang in self.SUMMARISER_SUPPORTED_LANGUAGES.split(",")
            if lang.strip()
        ]

    @property
    def llm_enabled(self) -> bool:
        """Return ``True`` when an LLM provider is configured and active."""
        return (
            self.SUMMARISER_LLM_PROVIDER.lower() != "none"
            and bool(self.SUMMARISER_LLM_API_KEY)
        )


def get_summariser_settings() -> SummariserSettings:
    """
    Factory that returns a :class:`SummariserSettings` instance.

    Returns:
        A fully-validated settings object with summariser-specific
        configuration loaded from the environment.
    """
    return SummariserSettings()
