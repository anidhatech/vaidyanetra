"""
High-level anonymisation service for VaidyaNetra.

Orchestrates the full anonymisation pipeline:

1. **Detection** -- Run the hybrid engine (regex + ClinicalBERT NER)
   to find PII/PHI entities in the input text.
2. **Replacement** -- Either redact entities with opaque tokens
   (``[AADHAAR]``) or pseudonymise them with synthetic values.
3. **Reporting** -- Build a detailed :class:`RedactionReport` with
   per-entity metadata, confidence scores, and detection-source
   attribution.

This module replaces the original ``anonymiser.py`` with a richer,
async-first implementation that supports NER, pseudonymisation, and
configurable detection strategies.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from vaidyanetra.services.anonymiser.schemas import (
    AnonymisationMode,
    DetectionStrategy,
    RedactionEntry,
    RedactionReport,
    RedactionType,
)
from vaidyanetra.services.anonymiser.services.hybrid_engine import (
    DetectionResult,
    HybridDetectionEngine,
)
from vaidyanetra.services.anonymiser.services.ner_engine import DetectedEntity
from vaidyanetra.services.anonymiser.services.pseudonymiser import (
    PseudonymisationResult,
    pseudonymise_entities,
)

logger = logging.getLogger(__name__)


# ── Result container ────────────────────────────────────────────────


@dataclass
class AnonymisationResult:
    """
    Container for the output of the anonymisation pipeline.

    Attributes:
        anonymised_text: Text with PII/PHI replaced.
        report: Detailed report of all redactions applied.
    """

    anonymised_text: str
    report: RedactionReport


# ── Service class ───────────────────────────────────────────────────


class AnonymisationService:
    """
    High-level anonymisation orchestrator.

    Combines detection, replacement, and reporting into a single
    async method.  Supports both redaction (opaque tokens) and
    pseudonymisation (synthetic values).

    Args:
        hybrid_engine: The hybrid detection engine (regex + NER).
    """

    def __init__(
        self,
        hybrid_engine: HybridDetectionEngine,
    ) -> None:
        self._engine = hybrid_engine

    async def anonymise(
        self,
        text: str,
        *,
        mode: AnonymisationMode = AnonymisationMode.REDACT,
        strategy: DetectionStrategy = DetectionStrategy.HYBRID,
        redaction_types: Optional[list[RedactionType]] = None,
        include_report: bool = True,
    ) -> AnonymisationResult:
        """
        Detect and anonymise PII/PHI in the given text.

        Args:
            text: Raw input text to process.
            mode: Whether to redact (opaque tokens) or pseudonymise
                (synthetic values).
            strategy: Which detection engine(s) to use.
            redaction_types: Optional subset of entity types to detect.
                ``None`` means detect all types.
            include_report: Whether to populate detailed report entries.

        Returns:
            An :class:`AnonymisationResult` containing the anonymised
            text and a redaction report.
        """
        start_time = time.perf_counter()

        # Determine which engines to use
        use_ner = strategy in (
            DetectionStrategy.HYBRID, DetectionStrategy.NER_ONLY,
        )
        use_regex = strategy in (
            DetectionStrategy.HYBRID, DetectionStrategy.REGEX_ONLY,
        )

        # Build entity type filter
        entity_type_set: Optional[set[str]] = None
        if redaction_types is not None:
            entity_type_set = {rt.value for rt in redaction_types}

        # Run detection
        detection: DetectionResult = await self._engine.detect(
            text,
            entity_types=entity_type_set,
            use_ner=use_ner,
            use_regex=use_regex,
        )

        # Perform replacement
        if mode == AnonymisationMode.PSEUDONYMISE:
            output_text, entries = self._pseudonymise(
                text, detection, include_report,
            )
        else:
            output_text, entries = self._redact(
                text, detection, include_report,
            )

        # Build report
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        redaction_counts: dict[str, int] = dict(
            Counter(e.entity_type for e in detection.entities)
        )

        report = RedactionReport(
            total_redactions=len(detection.entities),
            redaction_counts=redaction_counts,
            entries=entries if include_report else [],
            processing_time_ms=round(elapsed_ms + detection.detection_time_ms, 2),
            detection_strategy=strategy.value,
            mode=mode.value,
            regex_detections=detection.regex_count,
            ner_detections=detection.ner_count,
            boosted_detections=detection.boosted_count,
        )

        return AnonymisationResult(
            anonymised_text=output_text,
            report=report,
        )

    def _redact(
        self,
        text: str,
        detection: DetectionResult,
        include_report: bool,
    ) -> tuple[str, list[RedactionEntry]]:
        """
        Replace detected entities with opaque bracket tokens.

        Replaces from right to left to preserve character offsets.

        Args:
            text: Original input text.
            detection: Detection result with entities.
            include_report: Whether to build report entries.

        Returns:
            A 2-tuple of (redacted text, list of report entries).
        """
        output = text
        entries: list[RedactionEntry] = []

        for entity in reversed(detection.entities):
            replacement = f"[{entity.entity_type}]"
            output = output[:entity.start] + replacement + output[entity.end:]

            if include_report:
                try:
                    redaction_type = RedactionType(entity.entity_type)
                except ValueError:
                    # Entity type from NER that isn't in RedactionType enum
                    redaction_type = RedactionType.NAME  # Fallback

                entries.append(RedactionEntry(
                    redaction_type=redaction_type,
                    original_value=entity.text,
                    replacement=replacement,
                    start_position=entity.start,
                    end_position=entity.end,
                    confidence=entity.confidence,
                    detection_source=entity.source,
                ))

        entries.reverse()
        return output, entries

    def _pseudonymise(
        self,
        text: str,
        detection: DetectionResult,
        include_report: bool,
    ) -> tuple[str, list[RedactionEntry]]:
        """
        Replace detected entities with synthetic pseudonyms.

        Uses a per-request salt so the same entity always maps to the
        same pseudonym within a single request (referential consistency).

        Args:
            text: Original input text.
            detection: Detection result with entities.
            include_report: Whether to build report entries.

        Returns:
            A 2-tuple of (pseudonymised text, list of report entries).
        """
        salt = uuid.uuid4().hex

        result: PseudonymisationResult = pseudonymise_entities(
            text, detection.entities, salt,
        )

        entries: list[RedactionEntry] = []
        if include_report:
            for mapping in result.mappings:
                try:
                    redaction_type = RedactionType(mapping.entity_type)
                except ValueError:
                    redaction_type = RedactionType.NAME

                # Find the matching detected entity for confidence/source
                matched_entity = next(
                    (e for e in detection.entities
                     if e.start == mapping.start and e.end == mapping.end),
                    None,
                )

                entries.append(RedactionEntry(
                    redaction_type=redaction_type,
                    original_value=mapping.original,
                    replacement=mapping.pseudonym,
                    start_position=mapping.start,
                    end_position=mapping.end,
                    confidence=(
                        matched_entity.confidence
                        if matched_entity else 0.0
                    ),
                    detection_source=(
                        matched_entity.source
                        if matched_entity else "unknown"
                    ),
                ))

        return result.pseudonymised_text, entries
