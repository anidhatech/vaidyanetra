"""
Unit tests for VaidyaNetra common utilities and schemas.

Validates password hashing round-trips, file hashing consistency,
and Pydantic schema construction for HealthResponse, ErrorResponse,
and PaginationParams.
"""

from __future__ import annotations

import io
from datetime import datetime

import pytest

from vaidyanetra.common.schemas import (
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    PaginationParams,
)
from vaidyanetra.common.utils.hashing import (
    hash_bytes,
    hash_file,
    hash_password,
    hash_string,
    verify_password,
)


# -- Password hashing tests --------------------------------------------------


class TestHashPasswordAndVerify:
    """Tests for bcrypt password hashing and verification round-trip."""

    def test_hash_and_verify_success(self) -> None:
        """A hashed password verifies successfully against the original."""
        password = "S3cure-P@ssw0rd!"
        hashed = hash_password(password)

        assert hashed != password
        assert verify_password(password, hashed) is True

    def test_verify_wrong_password(self) -> None:
        """An incorrect password fails verification."""
        hashed = hash_password("correct-password")

        assert verify_password("wrong-password", hashed) is False

    def test_hash_is_unique_per_call(self) -> None:
        """Two calls with the same password produce different hashes (salted)."""
        password = "same-password"
        hash_a = hash_password(password)
        hash_b = hash_password(password)

        assert hash_a != hash_b
        assert verify_password(password, hash_a) is True
        assert verify_password(password, hash_b) is True

    def test_hash_output_format(self) -> None:
        """The hash string starts with the bcrypt prefix '$2b$'."""
        hashed = hash_password("test-password")

        assert hashed.startswith("$2b$")


# -- File hashing tests ------------------------------------------------------


class TestHashFile:
    """Tests for SHA-256 file hashing."""

    def test_hash_file_consistency(self) -> None:
        """Hashing the same content twice produces the same digest."""
        content = b"Hello, VaidyaNetra!"
        file_a = io.BytesIO(content)
        file_b = io.BytesIO(content)

        assert hash_file(file_a) == hash_file(file_b)

    def test_hash_file_length(self) -> None:
        """SHA-256 hex digest is exactly 64 characters."""
        file_obj = io.BytesIO(b"test content")
        digest = hash_file(file_obj)

        assert len(digest) == 64

    def test_hash_file_different_content(self) -> None:
        """Different content produces different digests."""
        digest_a = hash_file(io.BytesIO(b"content A"))
        digest_b = hash_file(io.BytesIO(b"content B"))

        assert digest_a != digest_b

    def test_hash_file_resets_position(self) -> None:
        """File position is reset to 0 after hashing."""
        file_obj = io.BytesIO(b"test content for position check")
        hash_file(file_obj)

        assert file_obj.tell() == 0

    def test_hash_bytes_matches_file(self) -> None:
        """hash_bytes and hash_file produce the same digest for identical content."""
        content = b"identical content"
        file_digest = hash_file(io.BytesIO(content))
        bytes_digest = hash_bytes(content)

        assert file_digest == bytes_digest

    def test_hash_string_produces_hex(self) -> None:
        """hash_string returns a 64-character lowercase hex string."""
        digest = hash_string("hello world")

        assert len(digest) == 64
        assert digest == digest.lower()
        assert all(c in "0123456789abcdef" for c in digest)


# -- HealthResponse schema tests ---------------------------------------------


class TestHealthResponseSchema:
    """Tests for the HealthResponse Pydantic model."""

    def test_health_response_valid(self) -> None:
        """A valid HealthResponse can be constructed with required fields."""
        response = HealthResponse(
            status="healthy",
            service="anonymiser",
            version="0.1.0",
        )

        assert response.status == "healthy"
        assert response.service == "anonymiser"
        assert response.version == "0.1.0"
        assert isinstance(response.timestamp, datetime)

    def test_health_response_with_details(self) -> None:
        """HealthResponse accepts optional details mapping."""
        response = HealthResponse(
            status="degraded",
            service="summariser",
            version="0.2.0",
            details={"database": "connected", "redis": "disconnected"},
        )

        assert response.details is not None
        assert response.details["database"] == "connected"
        assert response.details["redis"] == "disconnected"

    def test_health_response_serialization(self) -> None:
        """HealthResponse serialises to dict with all fields present."""
        response = HealthResponse(
            status="healthy",
            service="validator",
            version="1.0.0",
        )
        data = response.model_dump(mode="json")

        assert "status" in data
        assert "service" in data
        assert "version" in data
        assert "timestamp" in data


# -- ErrorResponse schema tests -----------------------------------------------


class TestErrorResponseSchema:
    """Tests for the ErrorResponse Pydantic model."""

    def test_error_response_minimal(self) -> None:
        """An ErrorResponse can be constructed with only required fields."""
        response = ErrorResponse(
            error="validation_error",
            message="Request validation failed.",
        )

        assert response.error == "validation_error"
        assert response.message == "Request validation failed."
        assert response.details == []
        assert response.request_id is None

    def test_error_response_with_details(self) -> None:
        """ErrorResponse accepts a list of ErrorDetail entries."""
        detail = ErrorDetail(
            field="email",
            message="Not a valid email address.",
            code="invalid_email",
        )
        response = ErrorResponse(
            error="validation_error",
            message="Validation failed.",
            details=[detail],
            request_id="req-test-123",
        )

        assert len(response.details) == 1
        assert response.details[0].field == "email"
        assert response.details[0].code == "invalid_email"
        assert response.request_id == "req-test-123"

    def test_error_response_serialization(self) -> None:
        """ErrorResponse serialises to dict correctly."""
        response = ErrorResponse(
            error="not_found",
            message="Resource not found.",
        )
        data = response.model_dump(mode="json")

        assert data["error"] == "not_found"
        assert "details" in data


# -- PaginationParams schema tests -------------------------------------------


class TestPaginationParams:
    """Tests for the PaginationParams Pydantic model."""

    def test_default_values(self) -> None:
        """Default pagination has page=1, page_size=20."""
        params = PaginationParams()

        assert params.page == 1
        assert params.page_size == 20
        assert params.sort_order == "asc"

    def test_offset_property(self) -> None:
        """Offset is correctly computed as (page - 1) * page_size."""
        params = PaginationParams(page=3, page_size=10)

        assert params.offset == 20

    def test_offset_page_one(self) -> None:
        """Page 1 has offset 0."""
        params = PaginationParams(page=1, page_size=25)

        assert params.offset == 0

    def test_limit_property(self) -> None:
        """Limit equals page_size."""
        params = PaginationParams(page=1, page_size=50)

        assert params.limit == 50

    def test_page_size_max_boundary(self) -> None:
        """page_size at maximum value (100) is accepted."""
        params = PaginationParams(page=1, page_size=100)

        assert params.page_size == 100
        assert params.limit == 100

    def test_page_size_exceeds_max(self) -> None:
        """page_size > 100 raises a validation error."""
        with pytest.raises(Exception):
            PaginationParams(page=1, page_size=101)

    def test_page_zero_invalid(self) -> None:
        """Page 0 is invalid (minimum is 1)."""
        with pytest.raises(Exception):
            PaginationParams(page=0)

    def test_sort_order_desc(self) -> None:
        """sort_order accepts 'desc'."""
        params = PaginationParams(sort_order="desc")

        assert params.sort_order == "desc"

    def test_sort_order_invalid(self) -> None:
        """Invalid sort_order raises a validation error."""
        with pytest.raises(Exception):
            PaginationParams(sort_order="invalid")
