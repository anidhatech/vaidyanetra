"""
Unit tests for the VaidyaNetra validator engine.

Validates compliance rule checks including clean document pass-through,
Aadhaar/PAN presence detection, required section verification,
compliance score calculation, and category-based filtering.
"""

from __future__ import annotations

import pytest

from vaidyanetra.services.validator.services.validator import validate_text


# -- Sample documents --------------------------------------------------------

_CLEAN_DOCUMENT = (
    "Patient Info\n"
    "Name: John Doe\n"
    "Age: 45\n"
    "\n"
    "Diagnosis\n"
    "Type-2 Diabetes Mellitus\n"
    "\n"
    "Treatment Plan\n"
    "Metformin 500mg BD for 3 months.\n"
    "\n"
    "Patient Consent\n"
    "I hereby consent to the treatment described above.\n"
    "\n"
    "Digitally Signed by Dr. Smith\n"
    "Date: 15/03/2025\n"
)

_DOCUMENT_WITH_AADHAAR = (
    "Patient Info\n"
    "Name: Rajesh Kumar\n"
    "Aadhaar: 2345 6789 0123\n"
    "\n"
    "Diagnosis\n"
    "Hypertension\n"
    "\n"
    "Treatment Plan\n"
    "Amlodipine 5mg OD\n"
    "\n"
    "Informed consent obtained.\n"
    "Digitally Signed\n"
)

_DOCUMENT_WITH_PAN = (
    "Patient Info\n"
    "Name: Priya Sharma\n"
    "PAN: ABCPK1234F\n"
    "\n"
    "Diagnosis\n"
    "Asthma\n"
    "\n"
    "Treatment Plan\n"
    "Inhaler prescribed.\n"
    "\n"
    "Patient consent form signed.\n"
    "Digitally signed by attending physician.\n"
)

_INCOMPLETE_DOCUMENT = (
    "This is a medical document.\n"
    "It does not have the required sections.\n"
    "No patient info, no diagnosis, no treatment plan.\n"
)


class TestValidateCleanDocument:
    """Tests for well-formed compliant documents."""

    def test_validate_clean_document(self) -> None:
        """A well-formed document with all required sections passes validation."""
        report = validate_text(_CLEAN_DOCUMENT)

        assert report.compliance_score > 0.0
        assert report.processing_time_ms >= 0.0

        pii_findings = [
            f for f in report.findings
            if f.rule_id in ("IND-PII-001", "IND-PII-002")
        ]
        assert len(pii_findings) == 0, (
            f"Clean document should not trigger PII warnings: {pii_findings}"
        )

    def test_clean_document_has_no_structure_errors(self) -> None:
        """Clean document has no missing-section findings."""
        report = validate_text(_CLEAN_DOCUMENT)

        structure_findings = [
            f for f in report.findings if f.rule_id == "IND-STR-001"
        ]
        assert len(structure_findings) == 0


class TestDetectAadhaarPresence:
    """Tests for Aadhaar number detection in documents."""

    def test_detect_aadhaar_presence(self) -> None:
        """Document containing an Aadhaar number triggers a PII warning."""
        report = validate_text(_DOCUMENT_WITH_AADHAAR)

        aadhaar_findings = [
            f for f in report.findings if f.rule_id == "IND-PII-001"
        ]
        assert len(aadhaar_findings) >= 1
        assert aadhaar_findings[0].severity.value == "warning"
        assert "Aadhaar" in aadhaar_findings[0].message

    def test_aadhaar_finding_has_location(self) -> None:
        """Aadhaar finding includes a line-number location."""
        report = validate_text(_DOCUMENT_WITH_AADHAAR)

        aadhaar_findings = [
            f for f in report.findings if f.rule_id == "IND-PII-001"
        ]
        assert len(aadhaar_findings) >= 1
        assert "Line" in aadhaar_findings[0].location


class TestDetectPanPresence:
    """Tests for PAN number detection in documents."""

    def test_detect_pan_presence(self) -> None:
        """Document containing a PAN number triggers a PII warning."""
        report = validate_text(_DOCUMENT_WITH_PAN)

        pan_findings = [
            f for f in report.findings if f.rule_id == "IND-PII-002"
        ]
        assert len(pan_findings) >= 1
        assert pan_findings[0].severity.value == "warning"
        assert "PAN" in pan_findings[0].message


class TestMissingRequiredSections:
    """Tests for required section detection."""

    def test_missing_required_sections(self) -> None:
        """Document missing required sections triggers structure findings."""
        report = validate_text(_INCOMPLETE_DOCUMENT)

        structure_findings = [
            f for f in report.findings if f.rule_id == "IND-STR-001"
        ]
        assert len(structure_findings) >= 1

        missing_sections = [f.message for f in structure_findings]
        has_missing = any(
            "missing" in msg.lower() for msg in missing_sections
        )
        assert has_missing, (
            f"Expected 'missing' in structure findings: {missing_sections}"
        )

    def test_missing_sections_are_errors(self) -> None:
        """Missing required sections are classified as ERROR severity."""
        report = validate_text(_INCOMPLETE_DOCUMENT)

        structure_findings = [
            f for f in report.findings if f.rule_id == "IND-STR-001"
        ]
        for finding in structure_findings:
            assert finding.severity.value == "error"


class TestComplianceScore:
    """Tests for compliance score calculation."""

    def test_compliance_score_clean_document(self) -> None:
        """Clean document has a high compliance score."""
        report = validate_text(_CLEAN_DOCUMENT)

        assert report.compliance_score >= 80.0

    def test_compliance_score_decreases_with_findings(self) -> None:
        """Document with issues has a lower score than a clean document."""
        clean_report = validate_text(_CLEAN_DOCUMENT)
        bad_report = validate_text(_INCOMPLETE_DOCUMENT)

        assert bad_report.compliance_score < clean_report.compliance_score

    def test_compliance_score_bounded(self) -> None:
        """Compliance score is between 0.0 and 100.0 inclusive."""
        report = validate_text(_INCOMPLETE_DOCUMENT)

        assert 0.0 <= report.compliance_score <= 100.0

    def test_is_compliant_flag(self) -> None:
        """is_compliant is False when ERROR-level findings exist."""
        report = validate_text(_INCOMPLETE_DOCUMENT)

        error_findings = [
            f for f in report.findings if f.severity.value == "error"
        ]
        if error_findings:
            assert report.is_compliant is False


class TestCategoryFilter:
    """Tests for rule category filtering."""

    def test_category_filter_pii_only(self) -> None:
        """Filtering to 'pii' category only checks PII rules."""
        report = validate_text(
            _DOCUMENT_WITH_AADHAAR,
            rule_categories=["pii"],
        )

        for finding in report.findings:
            assert finding.rule_id.startswith("IND-PII"), (
                f"Expected only PII findings, got rule_id={finding.rule_id}"
            )

    def test_category_filter_structure_only(self) -> None:
        """Filtering to 'structure' category only checks structure rules."""
        report = validate_text(
            _INCOMPLETE_DOCUMENT,
            rule_categories=["structure"],
        )

        for finding in report.findings:
            assert finding.rule_id.startswith("IND-STR"), (
                f"Expected only structure findings, got rule_id={finding.rule_id}"
            )

    def test_category_filter_empty_list(self) -> None:
        """Empty category list runs no rules, yields zero findings."""
        report = validate_text(
            _DOCUMENT_WITH_AADHAAR,
            rule_categories=[],
        )

        assert report.total_findings == 0

    def test_multiple_categories(self) -> None:
        """Multiple categories can be specified together."""
        report = validate_text(
            _DOCUMENT_WITH_AADHAAR,
            rule_categories=["pii", "consent"],
        )

        rule_prefixes = {f.rule_id.split("-")[1] for f in report.findings}
        allowed = {"PII", "HC"}
        assert rule_prefixes.issubset(allowed), (
            f"Unexpected rule prefixes: {rule_prefixes - allowed}"
        )
