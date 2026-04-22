"""
Unit tests for the VaidyaNetra anonymiser engine.

Validates PII/PHI detection and redaction for Aadhaar numbers, PAN,
email addresses, phone numbers, and combinations thereof.
"""

from __future__ import annotations

import pytest

from vaidyanetra.services.anonymiser.services.anonymiser import anonymise_text


class TestRedactAadhaar:
    """Tests for Aadhaar number detection and redaction."""

    def test_redact_aadhaar_space_separated(self) -> None:
        """Aadhaar formatted as '1234 5678 9012' is replaced with [AADHAAR]."""
        text = "Patient Aadhaar: 2345 6789 0123"
        result = anonymise_text(text)

        assert "[AADHAAR]" in result.anonymised_text
        assert "2345 6789 0123" not in result.anonymised_text
        assert result.report.total_redactions >= 1

    def test_redact_aadhaar_contiguous(self) -> None:
        """Aadhaar as contiguous 12 digits is detected and redacted."""
        text = "ID number is 234567890123 for the patient."
        result = anonymise_text(text)

        assert "[AADHAAR]" in result.anonymised_text
        assert "234567890123" not in result.anonymised_text

    def test_redact_aadhaar_hyphen_separated(self) -> None:
        """Aadhaar formatted with hyphens is detected and redacted."""
        text = "Aadhaar: 3456-7890-1234"
        result = anonymise_text(text)

        assert "[AADHAAR]" in result.anonymised_text
        assert "3456-7890-1234" not in result.anonymised_text


class TestRedactPan:
    """Tests for PAN number detection and redaction."""

    def test_redact_pan(self) -> None:
        """Standard PAN format 'ABCDE1234F' is replaced with [PAN]."""
        text = "PAN card number: ABCPK1234F submitted."
        result = anonymise_text(text)

        assert "[PAN]" in result.anonymised_text
        assert "ABCPK1234F" not in result.anonymised_text
        assert result.report.total_redactions >= 1

    def test_redact_pan_in_sentence(self) -> None:
        """PAN embedded within a sentence is correctly redacted."""
        text = "The taxpayer with PAN XYZPA5678Q filed returns."
        result = anonymise_text(text)

        assert "[PAN]" in result.anonymised_text
        assert "XYZPA5678Q" not in result.anonymised_text


class TestRedactEmail:
    """Tests for email address detection and redaction."""

    def test_redact_email(self) -> None:
        """Standard email address is replaced with [EMAIL]."""
        text = "Contact the doctor at user@example.com for details."
        result = anonymise_text(text)

        assert "[EMAIL]" in result.anonymised_text
        assert "user@example.com" not in result.anonymised_text
        assert result.report.total_redactions >= 1

    def test_redact_email_with_subdomains(self) -> None:
        """Email with subdomain is detected and redacted."""
        text = "Send reports to admin@mail.hospital.org please."
        result = anonymise_text(text)

        assert "[EMAIL]" in result.anonymised_text
        assert "admin@mail.hospital.org" not in result.anonymised_text


class TestRedactPhone:
    """Tests for Indian phone number detection and redaction."""

    def test_redact_phone_with_country_code(self) -> None:
        """Phone number with +91 prefix is replaced with [PHONE]."""
        text = "Call the patient at +91 98765 43210 for follow-up."
        result = anonymise_text(text)

        assert "[PHONE]" in result.anonymised_text
        assert "98765 43210" not in result.anonymised_text
        assert result.report.total_redactions >= 1

    def test_redact_phone_without_prefix(self) -> None:
        """10-digit Indian mobile number without prefix is redacted."""
        text = "Mobile: 9876543210"
        result = anonymise_text(text)

        assert "[PHONE]" in result.anonymised_text
        assert "9876543210" not in result.anonymised_text


class TestRedactMultiple:
    """Tests for documents containing multiple PII types."""

    def test_redact_multiple_pii_types(self) -> None:
        """Text with Aadhaar, PAN, email, and phone is fully redacted."""
        text = (
            "Patient record:\n"
            "Name: Dr. Rajesh Kumar\n"
            "Aadhaar: 2345 6789 0123\n"
            "PAN: ABCPK1234F\n"
            "Email: rajesh@hospital.com\n"
            "Phone: +91 98765 43210"
        )
        result = anonymise_text(text)

        assert "2345 6789 0123" not in result.anonymised_text
        assert "ABCPK1234F" not in result.anonymised_text
        assert "rajesh@hospital.com" not in result.anonymised_text
        assert "98765 43210" not in result.anonymised_text

        assert "[AADHAAR]" in result.anonymised_text
        assert "[PAN]" in result.anonymised_text
        assert "[EMAIL]" in result.anonymised_text
        assert "[PHONE]" in result.anonymised_text

        assert result.report.total_redactions >= 4

    def test_redaction_report_counts(self) -> None:
        """Redaction report correctly tallies counts by type."""
        text = (
            "Aadhaar: 2345 6789 0123, "
            "PAN: ABCPK1234F, "
            "Email: test@test.com"
        )
        result = anonymise_text(text)

        assert result.report.redaction_counts.get("AADHAAR", 0) >= 1
        assert result.report.redaction_counts.get("PAN", 0) >= 1
        assert result.report.redaction_counts.get("EMAIL", 0) >= 1


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_empty_text(self) -> None:
        """Empty string input returns empty output with zero redactions."""
        result = anonymise_text("")

        assert result.anonymised_text == ""
        assert result.report.total_redactions == 0
        assert result.report.entries == []

    def test_no_pii(self) -> None:
        """Text without any PII is returned unchanged."""
        text = "This is a clean medical report with no personal information."
        result = anonymise_text(text)

        assert result.anonymised_text == text
        assert result.report.total_redactions == 0

    def test_processing_time_recorded(self) -> None:
        """Processing time is a positive number in the report."""
        result = anonymise_text("Test text with Aadhaar 2345 6789 0123")

        assert result.report.processing_time_ms >= 0.0

    def test_report_entries_populated(self) -> None:
        """When include_report is True, entries list is populated."""
        text = "PAN: ABCPK1234F"
        result = anonymise_text(text, include_report=True)

        assert len(result.report.entries) >= 1
        entry = result.report.entries[0]
        assert entry.replacement == "[PAN]"
        assert entry.confidence > 0.0

    def test_report_entries_excluded(self) -> None:
        """When include_report is False, entries list is empty."""
        text = "PAN: ABCPK1234F"
        result = anonymise_text(text, include_report=False)

        assert result.report.entries == []
        assert result.report.total_redactions >= 1
