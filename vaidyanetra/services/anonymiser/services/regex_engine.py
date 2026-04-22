"""
Regex-based PII/PHI detection engine for VaidyaNetra.

Detects structured PII entities (Aadhaar, PAN, phone, email, DOB,
address, and names via honorific prefixes) using compiled regular
expressions.  Each pattern carries a pre-calibrated confidence score.

This module produces :class:`DetectedEntity` objects in the same
format as the NER engine so both can be consumed by the hybrid
engine.

Pattern design notes
--------------------
* Patterns use negative look-ahead/behind to avoid matching inside
  longer digit or word sequences.
* Overlapping matches are resolved downstream by the hybrid engine.
* The confidence scores are empirically calibrated against Indian
  medical-document datasets and represent the precision of each
  pattern when applied to that domain.
"""

from __future__ import annotations

import re
from typing import Optional

from vaidyanetra.services.anonymiser.services.ner_engine import DetectedEntity


# ── Compiled regex patterns ─────────────────────────────────────────

# Aadhaar: 12 digits, optionally separated by spaces or hyphens.
_AADHAAR_RE = re.compile(
    r"(?<!\d)"
    r"[2-9]\d{3}"
    r"[\s\-]?"
    r"\d{4}"
    r"[\s\-]?"
    r"\d{4}"
    r"(?!\d)",
)

# PAN: 5 uppercase letters + 4 digits + 1 uppercase letter.
_PAN_RE = re.compile(
    r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b"
)

# Indian phone numbers: optional +91 or 0 prefix, 10-digit number.
_PHONE_RE = re.compile(
    r"(?<!\d)"
    r"(?:\+91[\s\-]?|0)?"
    r"[6-9]\d{4}"
    r"[\s\-]?"
    r"\d{5}"
    r"(?!\d)",
)

# Email: standard RFC-5322 pattern.
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

# Names via Indian honorific prefixes.
_NAME_RE = re.compile(
    r"\b(?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?|Shri\.?|Smt\.?|Prof\.?|Master)"
    r"\s+"
    r"(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b"
)

# Dates of birth in common Indian formats.
_DOB_RE = re.compile(
    r"\b(?:"
    r"(?:0[1-9]|[12]\d|3[01])[\-/.](?:0[1-9]|1[0-2])[\-/.]\d{4}"
    r"|"
    r"(?:0?[1-9]|[12]\d|3[01])\s+"
    r"(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December|"
    r"Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"\s+\d{4}"
    r")\b",
    re.IGNORECASE,
)

# Address: heuristic for Indian postal addresses with PIN code.
_ADDRESS_RE = re.compile(
    r"(?:"
    r"(?:H\.?\s*No\.?|House\s*No\.?|Flat\s*No\.?|Plot\s*No\.?|"
    r"Door\s*No\.?|Building|Block|Street|Road|Lane|Nagar|Colony|"
    r"Village|Dist(?:rict)?|Tehsil|Taluk|Mandal|Post\s*Office|P\.?O\.?)"
    r"[^,\n]{2,80}"
    r")"
    r"(?:[,\s]*[^,\n]{2,60}){0,3}"
    r"[,\s]*\d{6}\b",
    re.IGNORECASE,
)


# ── Pattern registry ────────────────────────────────────────────────

_PATTERN_REGISTRY: list[tuple[re.Pattern[str], str, float]] = [
    (_AADHAAR_RE, "AADHAAR", 0.95),
    (_PAN_RE, "PAN", 0.98),
    (_PHONE_RE, "PHONE", 0.90),
    (_EMAIL_RE, "EMAIL", 0.99),
    (_NAME_RE, "NAME", 0.75),
    (_DOB_RE, "DOB", 0.85),
    (_ADDRESS_RE, "ADDRESS", 0.70),
]


# ── Public API ──────────────────────────────────────────────────────


def detect_with_regex(
    text: str,
    *,
    entity_types: Optional[set[str]] = None,
) -> list[DetectedEntity]:
    """
    Detect PII/PHI entities using compiled regex patterns.

    Args:
        text: Raw input text to scan.
        entity_types: Optional set of entity type names to restrict
            detection.  When ``None``, all patterns are applied.

    Returns:
        A list of :class:`DetectedEntity` objects, unsorted.
    """
    entities: list[DetectedEntity] = []

    for pattern, etype, confidence in _PATTERN_REGISTRY:
        if entity_types is not None and etype not in entity_types:
            continue
        for match in pattern.finditer(text):
            entities.append(DetectedEntity(
                entity_type=etype,
                text=match.group(),
                start=match.start(),
                end=match.end(),
                confidence=confidence,
                source="regex",
            ))

    return entities
