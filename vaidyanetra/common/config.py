"""Shared settings loaded from environment (with .env fallback).

Every service imports from here instead of reading os.environ directly.
Values default to local-dev friendly settings; production overrides come
from env vars or the platform's secrets manager.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Placeholder that MUST be overridden before running in production.
# Kept as a module-level constant so the production guard below can
# compare against a single source of truth.
_JWT_SECRET_PLACEHOLDER = "CHANGE-ME-IN-PRODUCTION"


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class Settings(BaseSettings):
    """Central settings. Fields are env-configurable (prefix ``VAIDYANETRA_``)."""

    model_config = SettingsConfigDict(
        env_prefix="VAIDYANETRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    ENVIRONMENT: Environment = Environment.DEVELOPMENT
    DEBUG: bool = False
    APP_NAME: str = "VaidyaNetra"
    APP_VERSION: str = "0.1.0"

    # Database
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/vaidyanetra",
        description="Async PostgreSQL connection string.",
    )
    DATABASE_POOL_SIZE: int = Field(default=10, ge=1)
    DATABASE_MAX_OVERFLOW: int = Field(default=20, ge=0)
    DATABASE_POOL_TIMEOUT: int = Field(default=30, ge=1)
    DATABASE_ECHO: bool = False

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_DEFAULT_TTL: int = Field(default=3600, ge=1)

    # Object storage (MinIO / S3-compatible)
    MINIO_URL: str = "localhost:9000"
    MINIO_ACCESS_KEY: str = "minioadmin"
    MINIO_SECRET_KEY: str = "minioadmin"
    MINIO_SECURE: bool = False
    MINIO_BUCKET_NAME: str = "vaidyanetra-documents"

    # Auth / JWT
    JWT_SECRET: str = Field(default=_JWT_SECRET_PLACEHOLDER)
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=30, ge=1)
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = Field(default=7, ge=1)

    # Logging
    LOG_LEVEL: LogLevel = LogLevel.INFO
    LOG_FORMAT: str = Field(default="json", description="'json' or 'console'")

    # CORS
    CORS_ORIGINS: str = "http://localhost:3000"

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def _normalise_cors(cls, value: str) -> str:
        if isinstance(value, str):
            return ",".join(o.strip() for o in value.split(",") if o.strip())
        return value

    @model_validator(mode="after")
    def _guard_production_defaults(self) -> "Settings":
        # Fail fast if someone deploys with the placeholder secret still in place.
        if self.ENVIRONMENT == Environment.PRODUCTION and self.JWT_SECRET == _JWT_SECRET_PLACEHOLDER:
            raise ValueError(
                "JWT_SECRET is still set to the development placeholder. "
                "Set VAIDYANETRA_JWT_SECRET via env or secrets manager before "
                "running in production."
            )
        # Minimum strength check — HS256 with a short secret is effectively broken.
        if self.ENVIRONMENT == Environment.PRODUCTION and len(self.JWT_SECRET) < 32:
            raise ValueError("JWT_SECRET must be at least 32 characters in production.")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == Environment.PRODUCTION

    @property
    def is_testing(self) -> bool:
        return self.ENVIRONMENT == Environment.TESTING


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a memoised Settings instance.

    Tests can bypass the cache via FastAPI's ``dependency_overrides`` or by
    calling ``get_settings.cache_clear()`` between cases.
    """
    return Settings()
