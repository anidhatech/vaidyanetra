"""
Core PII/PHI anonymisation engine for VaidyaNetra.

Detects and redacts personally identifiable information (PII) and
protected health information (PHI) from text using a combination of
compiled regular-expression patterns and contextual heuristics tuned
for Indian medical documents.

Supported entity types
----------------------
* **Aadhaar** -- 12-digit Indian Unique Identification number.
* **PAN** -- Permanent Account Number (Indian tax ID).
* **Phone** -- Indian phone numbers (mobile and landline).
* **Email** -- RFC-5322 email addresses.
* **Name** -- Basic name detection via Indian honorific prefixes.
* **DOB** -- Dates of birth in common Indian formats.
* **Address** -- Multi-line Indian postal addresses with PIN codes.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Optional

from vaidyanetra.services.anonymiser.schemas import (
    RedactionEntry,
    RedactionReport,
    RedactionType,
)


# ── Compiled regex patterns ──────────────────────────────────────────

# Aadhaar: 12 digits, optionally separated by spaces or hyphens.
# Pattern avoids matching inside longer digit sequences.
_AADHAAR_RE = re.compile(
    r"(?<!\d)"                    # not preceded by a digit
    r"[2-9]\d{3}"                 # first group: starts with 2-9
    r"[\s\-]?"                    # optional separator
    r"\d{4}"                      # second group
    r"[\s\-]?"                    # optional separator
    r"\d{4}"                      # third group
    r"(?!\d)",                    # not followed by a digit
)

# PAN: 5 uppercase letters + 4 digits + 1 uppercase letter.
_PAN_RE = re.compile(
    r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b"
)

# Indian phone numbers: optional +91 or 0 prefix, 10-digit number.
_PHONE_RE = re.compile(
    r"(?<!\d)"
    r"(?:\+91[\s\-]?|0)?"         # optional country/trunk code
    r"[6-9]\d{4}"                 # first five digits (starts 6-9)
    r"[\s\-]?"                    # optional separator
    r"\d{5}"                      # last five digits
    r"(?!\d)",
)

# Email: standard pattern.
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

# Names: detected via common Indian honorifics followed by name words.
# This is a heuristic -- production deployments should layer in a
# trained NER model for higher accuracy.
_NAME_RE = re.compile(
    r"\b(?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?|Shri\.?|Smt\.?|Prof\.?|Master)"
    r"\s+"
    r"(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b"
)

# Dates of birth in common Indian formats:
#   DD-MM-YYYY, DD/MM/YYYY, DD.MM.YYYY, DD Month YYYY
_DOB_RE = re.compile(
    r"\b(?:"
    # DD-MM-YYYY / DD/MM/YYYY / DD.MM.YYYY
    r"(?:0[1-9]|[12]\d|3[01])[\-/.](?:0[1-9]|1[0-2])[\-/.]\d{4}"
    r"|"
    # DD Month YYYY (full or abbreviated month names)
    r"(?:0?[1-9]|[12]\d|3[01])\s+"
    r"(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December|"
    r"Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"\s+\d{4}"
    r")\b",
    re.IGNORECASE,
)

# Address: heuristic for Indian postal addresses.
# Looks for common address keywords followed by text ending in a
# 6-digit PIN code.
_ADDRESS_RE = re.compile(
    r"(?:"
    r"(?:H\.?\s*No\.?|House\s*No\.?|Flat\s*No\.?|Plot\s*No\.?|"
    r"Door\s*No\.?|Building|Block|Street|Road|Lane|Nagar|Colony|"
    r"Village|Dist(?:rict)?|Tehsil|Taluk|Mandal|Post\s*Office|P\.?O\.?)"
    r"[^,\n]{2,80}"
    r")"
    r"(?:[,\s]*[^,\n]{2,60}){0,3}"   # up to 3 additional address parts
    r"[,\s]*\d{6}\b",                 # 6-digit PIN code
    re.IGNORECASE,
)


# ── Pattern registry ────────────────────────────────────────────────

@dataclass(frozen=True)
class _PatternSpec:
    """Internal specification linking a regex to its redaction type."""

    pattern: re.Pattern[str]
    redaction_type: RedactionType
    replacement: str
    confidence: float = 1.0


_ALL_PATTERNS: list[_PatternSpec] = [
    _PatternSpec(_AADHAAR_RE, RedactionType.AADHAAR, "[AADHAAR]", 0.95),
    _PatternSpec(_PAN_RE, RedactionType.PAN, "[PAN]", 0.98),
    _PatternSpec(_PHONE_RE, RedactionType.PHONE, "[PHONE]", 0.90),
    _PatternSpec(_EMAIL_RE, RedactionType.EMAIL, "[EMAIL]", 0.99),
    _PatternSpec(_NAME_RE, RedactionType.NAME, "[NAME]", 0.75),
    _PatternSpec(_DOB_RE, RedactionType.DOB, "[DOB]", 0.85),
    _PatternSpec(_ADDRESS_RE, RedactionType.ADDRESS, "[ADDRESS]", 0.70),
]


# ── Result data class ────────────────────────────────────────────────

@dataclass
class AnonymisationResult:
    """
    Container for the output of the anonymisation engine.

    Attributes:
        anonymised_text: Text with PII/PHI replaced by redaction tokens.
        report: Detailed report of all redactions applied.
    """

    anonymised_text: str
    report: RedactionReport


# ── Public API ───────────────────────────────────────────────────────


def anonymise_text(
    text: str,
    *,
    redaction_types: Optional[list[RedactionType]] = None,
    include_report: bool = True,
) -> AnonymisationResult:
    """
    Detect and redact PII/PHI from the supplied text.

    The function applies each registered regex pattern to the text,
    collects matches sorted by their start position, and replaces them
    from right to left so that character offsets remain valid.

    Args:
        text: Source text to anonymise.
        redaction_types: Optional subset of entity types to redact.
            When ``None`` all registered types are applied.
        include_report: When ``True`` a full :class:`RedactionReport`
            is populated; when ``False`` only the redacted text is
            returned and the report contains summary counts only.

    Returns:
        An :class:`AnonymisationResult` containing the redacted text
        and an optional report.
    """
    start_time = time.perf_counter()

    # Select applicable patterns
    active_patterns = _ALL_PATTERNS
    if redaction_types is not None:
        type_set = set(redaction_types)
        active_patterns = [p for p in _ALL_PATTERNS if p.redaction_type in type_set]

    # Collect all matches across all pattern types
    raw_matches: list[tuple[int, int, str, _PatternSpec]] = []
    for spec in active_patterns:
        for match in spec.pattern.finditer(text):
            raw_matches.append(
                (match.start(), match.end(), match.group(), spec)
            )

    # Sort by start position, then by longest match first for overlaps
    raw_matches.sort(key=lambda m: (m[0], -(m[1] - m[0])))

    # Remove overlapping matches -- keep the first (longest) match
    filtered: list[tuple[int, int, str, _PatternSpec]] = []
    last_end = -1
    for start, end, matched_text, spec in raw_matches:
        if start >= last_end:
            filtered.append((start, end, matched_text, spec))
            last_end = end

    # Build redaction entries and replace from right to left
    entries: list[RedactionEntry] = []
    redaction_counts: dict[str, int] = {}
    output = text

    for start, end, matched_text, spec in reversed(filtered):
        output = output[:start] + spec.replacement + output[end:]

        type_name = spec.redaction_type.value
        redaction_counts[type_name] = redaction_counts.get(type_name, 0) + 1

        if include_report:
            entries.append(
                RedactionEntry(
                    redaction_type=spec.redaction_type,
                    original_value=matched_text,
                    replacement=spec.replacement,
                    start_position=start,
                    end_position=end,
                    confidence=spec.confidence,
                )
            )

    # Entries were built in reverse; restore original order
    entries.reverse()

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    report = RedactionReport(
        total_redactions=len(filtered),
        redaction_counts=redaction_counts,
        entries=entries if include_report else [],
        processing_time_ms=round(elapsed_ms, 2),
    )

    return AnonymisationResult(anonymised_text=output, report=report)
