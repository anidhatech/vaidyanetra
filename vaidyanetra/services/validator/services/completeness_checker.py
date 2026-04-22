"""
Schema-driven completeness checker for regulatory submissions.

Validates documents against a configurable field schema that defines
required and optional fields for Indian healthcare regulatory
submissions (CDSCO, ICMR, pharmacovigilance forms, etc.).

The schema can be loaded from an external JSON file or falls back to
a built-in default covering common ICSR/SAE report fields.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.validator.schemas import (
    MissingField,
    ValidationSeverity,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Field schema definition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldSpec:
    """Specification for a single expected field in a submission."""

    name: str
    section: str = ""
    required: bool = True
    severity: str = "error"
    aliases: tuple[str, ...] = ()
    pattern: str = ""


# ---------------------------------------------------------------------------
# Built-in schema for Indian regulatory submissions
# ---------------------------------------------------------------------------

_BUILTIN_SCHEMA: list[FieldSpec] = [
    # Patient demographics
    FieldSpec(
        name="patient_name",
        section="Patient Information",
        required=True,
        aliases=("patient name", "name of patient", "patient's name"),
    ),
    FieldSpec(
        name="patient_age",
        section="Patient Information",
        required=True,
        aliases=("age", "patient age", "age of patient", "dob", "date of birth"),
    ),
    FieldSpec(
        name="patient_gender",
        section="Patient Information",
        required=True,
        aliases=("gender", "sex", "patient gender", "patient sex"),
    ),
    FieldSpec(
        name="patient_weight",
        section="Patient Information",
        required=False,
        severity="warning",
        aliases=("weight", "body weight", "patient weight"),
    ),

    # Reporter / facility
    FieldSpec(
        name="reporter_name",
        section="Reporter Information",
        required=True,
        aliases=("reporter", "reported by", "reporting physician", "investigator"),
    ),
    FieldSpec(
        name="reporting_facility",
        section="Reporter Information",
        required=True,
        aliases=(
            "facility", "hospital", "institution", "clinical site",
            "study site", "reporting centre",
        ),
    ),
    FieldSpec(
        name="report_date",
        section="Reporter Information",
        required=True,
        aliases=("date of report", "reporting date", "report date"),
        pattern=r"\b\d{2}[/\-]\d{2}[/\-]\d{4}\b",
    ),

    # Event details
    FieldSpec(
        name="adverse_event",
        section="Event Description",
        required=True,
        aliases=(
            "adverse event", "adverse reaction", "ae description",
            "sae description", "event description", "nature of event",
        ),
    ),
    FieldSpec(
        name="event_onset_date",
        section="Event Description",
        required=True,
        aliases=(
            "onset date", "date of onset", "event date",
            "date of event", "onset of event",
        ),
        pattern=r"\b\d{2}[/\-]\d{2}[/\-]\d{4}\b",
    ),
    FieldSpec(
        name="event_outcome",
        section="Event Description",
        required=True,
        aliases=(
            "outcome", "event outcome", "patient outcome",
            "recovered", "not recovered", "fatal", "recovering",
        ),
    ),
    FieldSpec(
        name="event_severity",
        section="Event Description",
        required=True,
        aliases=(
            "severity", "seriousness", "serious", "non-serious",
            "seriousness criteria", "severity grade",
        ),
    ),

    # Suspect product
    FieldSpec(
        name="suspect_drug",
        section="Suspect Product",
        required=True,
        aliases=(
            "suspect drug", "suspect product", "suspected drug",
            "drug name", "medication", "suspect medication",
            "investigational product",
        ),
    ),
    FieldSpec(
        name="drug_dosage",
        section="Suspect Product",
        required=True,
        severity="warning",
        aliases=(
            "dosage", "dose", "drug dose", "daily dose",
            "dose regimen", "posology",
        ),
    ),
    FieldSpec(
        name="drug_indication",
        section="Suspect Product",
        required=False,
        severity="warning",
        aliases=(
            "indication", "drug indication", "reason for use",
            "therapeutic indication",
        ),
    ),
    FieldSpec(
        name="batch_number",
        section="Suspect Product",
        required=False,
        severity="info",
        aliases=("batch no", "batch number", "lot number", "lot no"),
    ),

    # Diagnosis
    FieldSpec(
        name="diagnosis",
        section="Medical History",
        required=True,
        aliases=("diagnosis", "clinical diagnosis", "primary diagnosis"),
    ),
    FieldSpec(
        name="medical_history",
        section="Medical History",
        required=False,
        severity="warning",
        aliases=(
            "medical history", "relevant history", "past medical history",
            "concomitant conditions",
        ),
    ),

    # Regulatory
    FieldSpec(
        name="consent",
        section="Regulatory",
        required=True,
        aliases=(
            "consent", "informed consent", "patient consent",
            "written consent", "consent form",
        ),
    ),
    FieldSpec(
        name="causality_assessment",
        section="Regulatory",
        required=False,
        severity="warning",
        aliases=(
            "causality", "causality assessment", "causal relationship",
            "who-umc", "naranjo",
        ),
    ),
]


# ---------------------------------------------------------------------------
# Schema loader
# ---------------------------------------------------------------------------


def _load_schema(schema_path: str) -> list[FieldSpec]:
    """Load field schema from a JSON file, or use built-in defaults."""
    if not schema_path:
        return _BUILTIN_SCHEMA

    path = Path(schema_path)
    if not path.exists():
        logger.warning(
            "schema_file_not_found",
            path=schema_path,
            message="Using built-in schema.",
        )
        return _BUILTIN_SCHEMA

    with open(path) as f:
        raw = json.load(f)

    specs: list[FieldSpec] = []
    for item in raw.get("fields", []):
        specs.append(FieldSpec(
            name=item["name"],
            section=item.get("section", ""),
            required=item.get("required", True),
            severity=item.get("severity", "error"),
            aliases=tuple(item.get("aliases", [])),
            pattern=item.get("pattern", ""),
        ))

    logger.info("schema_loaded", path=schema_path, field_count=len(specs))
    return specs or _BUILTIN_SCHEMA


# ---------------------------------------------------------------------------
# Completeness check
# ---------------------------------------------------------------------------


def check_completeness(
    text: str,
    *,
    schema_path: str = "",
) -> tuple[list[MissingField], float]:
    """
    Check a regulatory submission for missing required/optional fields.

    Scans the document text for the presence of each field defined in
    the schema, using field aliases and optional regex patterns.

    Args:
        text: Full submission text.
        schema_path: Path to custom schema JSON, or empty for built-in.

    Returns:
        Tuple of (missing_fields, completeness_ratio).
        completeness_ratio is present_required / total_required.
    """
    schema = _load_schema(schema_path)
    text_lower = text.lower()

    missing: list[MissingField] = []
    total_required = 0
    present_required = 0

    for field_spec in schema:
        if field_spec.required:
            total_required += 1

        found = _field_present(text_lower, text, field_spec)

        if found:
            if field_spec.required:
                present_required += 1
        else:
            severity_map = {
                "info": ValidationSeverity.INFO,
                "warning": ValidationSeverity.WARNING,
                "error": ValidationSeverity.ERROR,
                "critical": ValidationSeverity.CRITICAL,
            }
            missing.append(MissingField(
                field_name=field_spec.name,
                section=field_spec.section,
                required=field_spec.required,
                severity=severity_map.get(
                    field_spec.severity, ValidationSeverity.ERROR,
                ),
            ))

    completeness_ratio = (
        present_required / total_required if total_required > 0 else 1.0
    )

    return missing, completeness_ratio


def _field_present(
    text_lower: str,
    text_original: str,
    field_spec: FieldSpec,
) -> bool:
    """Check whether a field is present in the document."""
    # Check aliases (case-insensitive substring match)
    all_names = (field_spec.name.replace("_", " "),) + field_spec.aliases
    for alias in all_names:
        if alias.lower() in text_lower:
            return True

    # Check regex pattern if provided
    if field_spec.pattern:
        if re.search(field_spec.pattern, text_original):
            return True

    return False
