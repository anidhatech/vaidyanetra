"""
Core compliance validation engine for VaidyaNetra.

Checks medical and regulatory documents against Indian healthcare
compliance rules using regex-based pattern matching and structural
analysis.

Built-in rule categories
------------------------
* **consent** -- Patient consent clause requirements.
* **pii** -- Presence of un-anonymised PII (Aadhaar, PAN).
* **format** -- Date format and structural format compliance.
* **structure** -- Required document sections and fields.
* **prescription** -- Prescription and drug-name format compliance.
* **signature** -- Digital signature placeholder requirements.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from vaidyanetra.services.validator.schemas import (
    ValidationFinding,
    ValidationReport,
    ValidationSeverity,
)


# -- Rule dataclass ----------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """
    A single compliance validation rule.

    Attributes:
        id: Unique rule identifier (e.g. ``IND-HC-001``).
        name: Short human-readable rule name.
        category: Category grouping (e.g. ``consent``, ``pii``).
        severity: Default severity when this rule triggers.
        check: Callable that receives the document text and returns a
            list of :class:`ValidationFinding` instances. An empty list
            means the rule passed.
    """

    id: str
    name: str
    category: str
    severity: ValidationSeverity
    check: Callable[[str], list[ValidationFinding]]


# -- Compiled regex patterns -------------------------------------------------

# Aadhaar: 12 digits optionally separated by spaces or hyphens.
_AADHAAR_RE = re.compile(
    r"(?<!\d)"
    r"[2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4}"
    r"(?!\d)",
)

# PAN: 5 uppercase letters + 4 digits + 1 uppercase letter.
_PAN_RE = re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b")

# Indian date format DD/MM/YYYY or DD-MM-YYYY.
_INDIAN_DATE_RE = re.compile(
    r"\b(?:0[1-9]|[12]\d|3[01])[/\-](?:0[1-9]|1[0-2])[/\-]\d{4}\b"
)

# Non-Indian date formats: MM/DD/YYYY, YYYY-MM-DD (ISO).
_NON_INDIAN_DATE_RE = re.compile(
    r"\b(?:"
    r"\d{4}[\-/](?:0[1-9]|1[0-2])[\-/](?:0[1-9]|[12]\d|3[01])"
    r"|"
    r"(?:0[1-9]|1[0-2])[/\-](?:0[1-9]|[12]\d|3[01])[/\-]\d{4}"
    r")\b"
)

# Drug name pattern: common Indian pharmaceutical names.
_DRUG_NAME_RE = re.compile(
    r"\b(?:Tab(?:let)?|Cap(?:sule)?|Inj(?:ection)?|Syp|Syr(?:up)?|"
    r"Oint(?:ment)?|Drops|Cream|Gel|Powder|Susp(?:ension)?)"
    r"\.?\s+"
    r"[A-Z][a-zA-Z\-]+(?:\s+\d+\s*(?:mg|mcg|ml|g|IU|%))?"
    r"\b",
    re.IGNORECASE,
)

# Prescription dosage pattern: e.g. "1-0-1", "1 BD", "TDS", "QID".
_DOSAGE_RE = re.compile(
    r"\b(?:"
    r"\d[\-]\d[\-]\d"
    r"|"
    r"(?:OD|BD|TDS|QID|HS|SOS|PRN|AC|PC|STAT)"
    r")\b",
    re.IGNORECASE,
)

# Required section headings for Indian medical documents.
_REQUIRED_SECTIONS = [
    "patient info",
    "diagnosis",
    "treatment plan",
]

# Consent-related keywords.
_CONSENT_KEYWORDS = [
    "consent",
    "informed consent",
    "patient consent",
    "i hereby consent",
    "consent form",
    "written consent",
]

# Digital signature keywords.
_SIGNATURE_KEYWORDS = [
    "digital signature",
    "digitally signed",
    "electronic signature",
    "e-signature",
    "signature of",
    "signed by",
    "authorized signatory",
    "authorised signatory",
]


# -- Individual rule check functions -----------------------------------------


def _check_consent_clause(text: str) -> list[ValidationFinding]:
    """
    Check whether the document contains a patient consent clause.

    Indian Clinical Establishments Act and state-level regulations
    require documented patient consent for medical procedures.

    Args:
        text: Full document text.

    Returns:
        A list with one finding if no consent language is found,
        or an empty list if consent language is present.
    """
    text_lower = text.lower()
    for keyword in _CONSENT_KEYWORDS:
        if keyword in text_lower:
            return []
    return [
        ValidationFinding(
            rule_id="IND-HC-001",
            severity=ValidationSeverity.ERROR,
            message="Patient consent clause is missing from the document.",
            location="Document-wide",
            suggestion=(
                "Add a patient consent clause as required by the Indian "
                "Clinical Establishments Act. Include language such as "
                "'informed consent' or 'patient consent'."
            ),
        )
    ]


def _check_aadhaar_presence(text: str) -> list[ValidationFinding]:
    """
    Warn if un-anonymised Aadhaar numbers are present.

    Aadhaar numbers in medical documents should be anonymised to
    comply with DPDPA 2023 and Aadhaar Act provisions.

    Args:
        text: Full document text.

    Returns:
        A finding for each Aadhaar number detected.
    """
    findings: list[ValidationFinding] = []
    for match in _AADHAAR_RE.finditer(text):
        line_num = text[:match.start()].count("\n") + 1
        findings.append(
            ValidationFinding(
                rule_id="IND-PII-001",
                severity=ValidationSeverity.WARNING,
                message=(
                    "Un-anonymised Aadhaar number detected. "
                    "This should be redacted before distribution."
                ),
                location=f"Line {line_num}",
                suggestion=(
                    "Use the VaidyaNetra Anonymiser service to redact "
                    "Aadhaar numbers before sharing this document."
                ),
            )
        )
    return findings


def _check_pan_presence(text: str) -> list[ValidationFinding]:
    """
    Warn if un-anonymised PAN numbers are present.

    PAN numbers are sensitive financial identifiers and should be
    anonymised in medical documents.

    Args:
        text: Full document text.

    Returns:
        A finding for each PAN number detected.
    """
    findings: list[ValidationFinding] = []
    for match in _PAN_RE.finditer(text):
        line_num = text[:match.start()].count("\n") + 1
        findings.append(
            ValidationFinding(
                rule_id="IND-PII-002",
                severity=ValidationSeverity.WARNING,
                message=(
                    "Un-anonymised PAN number detected. "
                    "This should be redacted before distribution."
                ),
                location=f"Line {line_num}",
                suggestion=(
                    "Use the VaidyaNetra Anonymiser service to redact "
                    "PAN numbers before sharing this document."
                ),
            )
        )
    return findings


def _check_date_format(text: str) -> list[ValidationFinding]:
    """
    Validate that dates use Indian DD/MM/YYYY or DD-MM-YYYY format.

    Indian government and healthcare documents should use the
    DD/MM/YYYY date format as per Bureau of Indian Standards.

    Args:
        text: Full document text.

    Returns:
        A finding for each date in a non-Indian format.
    """
    findings: list[ValidationFinding] = []
    indian_dates = set()
    for match in _INDIAN_DATE_RE.finditer(text):
        indian_dates.add(match.span())

    for match in _NON_INDIAN_DATE_RE.finditer(text):
        if match.span() not in indian_dates:
            line_num = text[:match.start()].count("\n") + 1
            findings.append(
                ValidationFinding(
                    rule_id="IND-FMT-001",
                    severity=ValidationSeverity.WARNING,
                    message=(
                        f"Date '{match.group()}' does not follow the Indian "
                        "DD/MM/YYYY format."
                    ),
                    location=f"Line {line_num}",
                    suggestion=(
                        "Use DD/MM/YYYY or DD-MM-YYYY date format as per "
                        "Bureau of Indian Standards for healthcare documents."
                    ),
                )
            )
    return findings


def _check_required_sections(text: str) -> list[ValidationFinding]:
    """
    Check that the document contains required standard sections.

    Indian medical records should include Patient Info, Diagnosis,
    and Treatment Plan sections as per Clinical Establishments Act
    minimum standards.

    Args:
        text: Full document text.

    Returns:
        A finding for each missing required section.
    """
    findings: list[ValidationFinding] = []
    text_lower = text.lower()

    for section in _REQUIRED_SECTIONS:
        if section not in text_lower:
            findings.append(
                ValidationFinding(
                    rule_id="IND-STR-001",
                    severity=ValidationSeverity.ERROR,
                    message=(
                        f"Required section '{section.title()}' is missing "
                        "from the document."
                    ),
                    location="Document-wide",
                    suggestion=(
                        f"Add a '{section.title()}' section to comply with "
                        "Clinical Establishments Act minimum documentation "
                        "standards."
                    ),
                )
            )

    return findings


def _check_drug_name_format(text: str) -> list[ValidationFinding]:
    """
    Validate drug name entries against standard prescription format.

    Prescriptions should follow Indian Medical Council guidelines
    with drug name, strength, dosage form, and dosage schedule.

    Args:
        text: Full document text.

    Returns:
        Findings for drug entries missing proper dosage information.
    """
    findings: list[ValidationFinding] = []
    drug_matches = list(_DRUG_NAME_RE.finditer(text))

    for match in drug_matches:
        drug_text = match.group()
        line_num = text[:match.start()].count("\n") + 1
        context_end = min(match.end() + 50, len(text))
        context_after = text[match.end():context_end]

        if not _DOSAGE_RE.search(drug_text + context_after):
            findings.append(
                ValidationFinding(
                    rule_id="IND-RX-001",
                    severity=ValidationSeverity.WARNING,
                    message=(
                        f"Drug entry '{drug_text.strip()}' may be missing "
                        "a dosage schedule (e.g. 1-0-1, BD, TDS)."
                    ),
                    location=f"Line {line_num}",
                    suggestion=(
                        "Include dosage frequency (e.g. 1-0-1, BD, TDS, "
                        "OD) after each drug entry as per Indian Medical "
                        "Council prescription guidelines."
                    ),
                )
            )

    return findings


def _check_prescription_format(text: str) -> list[ValidationFinding]:
    """
    Check overall prescription formatting compliance.

    A valid Indian prescription should include prescriber details
    (registration number) and the Rx symbol.

    Args:
        text: Full document text.

    Returns:
        Findings for missing prescription format elements.
    """
    findings: list[ValidationFinding] = []
    text_lower = text.lower()

    has_rx = "rx" in text_lower or "\u211e" in text
    has_drug = bool(_DRUG_NAME_RE.search(text))

    if has_drug and not has_rx:
        findings.append(
            ValidationFinding(
                rule_id="IND-RX-002",
                severity=ValidationSeverity.INFO,
                message=(
                    "Prescription symbol (Rx) not found. Documents "
                    "containing drug entries should include the Rx header."
                ),
                location="Document-wide",
                suggestion=(
                    "Add the 'Rx' symbol or prescription header before "
                    "drug entries as per standard prescription format."
                ),
            )
        )

    reg_pattern = re.compile(
        r"\b(?:reg(?:istration)?\.?\s*(?:no\.?|number))\b",
        re.IGNORECASE,
    )
    if has_drug and not reg_pattern.search(text):
        findings.append(
            ValidationFinding(
                rule_id="IND-RX-003",
                severity=ValidationSeverity.ERROR,
                message=(
                    "Prescriber registration number is missing. Indian "
                    "Medical Council requires prescriber identification."
                ),
                location="Document-wide",
                suggestion=(
                    "Include the prescriber's medical registration number "
                    "(e.g. 'Reg. No. 12345') as required by the Indian "
                    "Medical Council Act."
                ),
            )
        )

    return findings


def _check_digital_signature(text: str) -> list[ValidationFinding]:
    """
    Check for digital signature placeholder or reference.

    Electronic Health Records (EHR) Standards for India recommend
    digital signatures for document authenticity and integrity.

    Args:
        text: Full document text.

    Returns:
        A finding if no digital signature reference is found.
    """
    text_lower = text.lower()
    for keyword in _SIGNATURE_KEYWORDS:
        if keyword in text_lower:
            return []
    return [
        ValidationFinding(
            rule_id="IND-SIG-001",
            severity=ValidationSeverity.INFO,
            message=(
                "No digital signature reference found in the document."
            ),
            location="Document-wide",
            suggestion=(
                "Include a digital signature or 'Digitally Signed' "
                "placeholder as recommended by Indian EHR Standards "
                "for document authenticity."
            ),
        )
    ]


# -- Rule registry -----------------------------------------------------------

_ALL_RULES: list[Rule] = [
    Rule(
        id="IND-HC-001",
        name="Patient Consent Clause",
        category="consent",
        severity=ValidationSeverity.ERROR,
        check=_check_consent_clause,
    ),
    Rule(
        id="IND-PII-001",
        name="Aadhaar Presence Warning",
        category="pii",
        severity=ValidationSeverity.WARNING,
        check=_check_aadhaar_presence,
    ),
    Rule(
        id="IND-PII-002",
        name="PAN Presence Warning",
        category="pii",
        severity=ValidationSeverity.WARNING,
        check=_check_pan_presence,
    ),
    Rule(
        id="IND-FMT-001",
        name="Date Format Validation",
        category="format",
        severity=ValidationSeverity.WARNING,
        check=_check_date_format,
    ),
    Rule(
        id="IND-STR-001",
        name="Required Sections Check",
        category="structure",
        severity=ValidationSeverity.ERROR,
        check=_check_required_sections,
    ),
    Rule(
        id="IND-RX-001",
        name="Drug Name Dosage Validation",
        category="prescription",
        severity=ValidationSeverity.WARNING,
        check=_check_drug_name_format,
    ),
    Rule(
        id="IND-RX-002",
        name="Prescription Rx Symbol Check",
        category="prescription",
        severity=ValidationSeverity.INFO,
        check=_check_prescription_format,
    ),
    Rule(
        id="IND-SIG-001",
        name="Digital Signature Placeholder",
        category="signature",
        severity=ValidationSeverity.INFO,
        check=_check_digital_signature,
    ),
]

# Severity ordering for threshold filtering.
_SEVERITY_ORDER: dict[ValidationSeverity, int] = {
    ValidationSeverity.INFO: 0,
    ValidationSeverity.WARNING: 1,
    ValidationSeverity.ERROR: 2,
    ValidationSeverity.CRITICAL: 3,
}


# -- Public API ---------------------------------------------------------------


def validate_text(
    text: str,
    *,
    rule_categories: Optional[list[str]] = None,
    severity_threshold: str = "INFO",
    document_id: str = "",
) -> ValidationReport:
    """
    Validate the supplied text against Indian healthcare compliance rules.

    Applies each registered rule to the text, collects findings, and
    computes a compliance score. Rules can be filtered by category.

    Args:
        text: Source text to validate.
        rule_categories: Optional list of rule categories to apply.
            When ``None`` all registered rules are applied.
        severity_threshold: Minimum severity for findings to be
            included in the report. One of ``INFO``, ``WARNING``,
            ``ERROR``, ``CRITICAL``.
        document_id: Optional document identifier for the report.

    Returns:
        A :class:`ValidationReport` with findings and compliance score.
    """
    start_time = time.perf_counter()

    # Select applicable rules
    active_rules = _ALL_RULES
    if rule_categories is not None:
        category_set = {c.lower() for c in rule_categories}
        active_rules = [
            r for r in _ALL_RULES if r.category.lower() in category_set
        ]

    # Determine severity threshold
    threshold_key = severity_threshold.strip().upper()
    threshold_enum = ValidationSeverity(threshold_key.lower())
    threshold_order = _SEVERITY_ORDER.get(threshold_enum, 0)

    # Run all rules and collect findings
    all_findings: list[ValidationFinding] = []
    for rule in active_rules:
        rule_findings = rule.check(text)
        all_findings.extend(rule_findings)

    # Filter by severity threshold
    filtered_findings = [
        f for f in all_findings
        if _SEVERITY_ORDER.get(f.severity, 0) >= threshold_order
    ]

    # Count findings by severity
    findings_by_severity: dict[str, int] = {}
    for finding in filtered_findings:
        key = finding.severity.value
        findings_by_severity[key] = findings_by_severity.get(key, 0) + 1

    # Determine compliance: no ERROR or CRITICAL findings means compliant
    error_count = findings_by_severity.get("error", 0)
    critical_count = findings_by_severity.get("critical", 0)
    is_compliant = (error_count + critical_count) == 0

    # Compute compliance score
    total_rules = len(active_rules) if active_rules else 1
    penalty = 0.0
    for finding in filtered_findings:
        if finding.severity == ValidationSeverity.CRITICAL:
            penalty += 25.0
        elif finding.severity == ValidationSeverity.ERROR:
            penalty += 15.0
        elif finding.severity == ValidationSeverity.WARNING:
            penalty += 5.0
        elif finding.severity == ValidationSeverity.INFO:
            penalty += 1.0

    compliance_score = max(0.0, min(100.0, 100.0 - penalty))

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return ValidationReport(
        document_id=document_id,
        total_findings=len(filtered_findings),
        findings_by_severity=findings_by_severity,
        findings=filtered_findings,
        is_compliant=is_compliant,
        compliance_score=round(compliance_score, 1),
        processing_time_ms=round(elapsed_ms, 2),
    )
