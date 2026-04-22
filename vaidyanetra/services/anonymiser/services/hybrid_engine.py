"""
Hybrid PII/PHI detection engine for VaidyaNetra.

Merges entity detections from two complementary sources:

1. **Regex engine** -- high-precision patterns for structured
   identifiers (Aadhaar, PAN, phone, email, dates, addresses).
2. **NER engine** -- ClinicalBERT transformer for contextual
   entities that regex alone cannot reliably capture (names,
   diagnoses, medications, procedures, hospital IDs).

Overlap resolution
------------------
When both engines detect overlapping spans, the hybrid engine keeps
the detection with the higher confidence score.  If confidence is
equal, the NER detection is preferred (it has contextual awareness).

Confidence boosting
-------------------
When *both* engines agree on an entity (same type and overlapping
span), the confidence is boosted to ``min(1.0, max + 0.05)`` since
corroboration from two independent sources indicates higher
reliability.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

from vaidyanetra.services.anonymiser.services.ner_engine import (
    DetectedEntity,
    NERDetectionEngine,
)
from vaidyanetra.services.anonymiser.services.regex_engine import (
    detect_with_regex,
)

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """
    Result of hybrid entity detection.

    Attributes:
        entities: Merged, de-duplicated list of detected entities
            sorted by start position.
        regex_count: Number of entities contributed by the regex engine.
        ner_count: Number of entities contributed by the NER engine.
        boosted_count: Number of entities whose confidence was boosted
            by corroboration from both engines.
        detection_time_ms: Wall-clock time for the detection pass.
    """

    entities: list[DetectedEntity]
    regex_count: int = 0
    ner_count: int = 0
    boosted_count: int = 0
    detection_time_ms: float = 0.0


def _spans_overlap(a: DetectedEntity, b: DetectedEntity) -> bool:
    """Return ``True`` if two entity spans overlap."""
    return a.start < b.end and b.start < a.end


def _compute_overlap_ratio(a: DetectedEntity, b: DetectedEntity) -> float:
    """Return the Jaccard-like overlap ratio between two spans."""
    overlap_start = max(a.start, b.start)
    overlap_end = min(a.end, b.end)
    overlap_len = max(0, overlap_end - overlap_start)
    union_len = max(a.end, b.end) - min(a.start, b.start)
    if union_len == 0:
        return 0.0
    return overlap_len / union_len


def _merge_entities(
    regex_entities: list[DetectedEntity],
    ner_entities: list[DetectedEntity],
    overlap_threshold: float = 0.5,
) -> tuple[list[DetectedEntity], int]:
    """
    Merge entity lists from regex and NER engines with overlap resolution.

    For each pair of overlapping entities (overlap ratio ≥ threshold):

    * If they agree on entity type, keep the higher-confidence one
      and boost its confidence (corroboration).
    * If they disagree on type, keep the higher-confidence one.

    Args:
        regex_entities: Entities from the regex engine.
        ner_entities: Entities from the NER engine.
        overlap_threshold: Minimum overlap ratio to consider two
            entities as referring to the same span.

    Returns:
        A 2-tuple of (merged entity list, number of boosted entities).
    """
    # Start with all regex entities
    merged: list[DetectedEntity] = list(regex_entities)
    used_regex: set[int] = set()
    boosted = 0

    for ner_ent in ner_entities:
        best_overlap_idx: int | None = None
        best_overlap_ratio: float = 0.0

        for idx, reg_ent in enumerate(merged):
            if idx in used_regex:
                continue
            ratio = _compute_overlap_ratio(ner_ent, reg_ent)
            if ratio >= overlap_threshold and ratio > best_overlap_ratio:
                best_overlap_idx = idx
                best_overlap_ratio = ratio

        if best_overlap_idx is not None:
            existing = merged[best_overlap_idx]
            used_regex.add(best_overlap_idx)

            # Both engines found a match at this position
            if existing.entity_type == ner_ent.entity_type:
                # Agreement: boost confidence
                best_conf = max(existing.confidence, ner_ent.confidence)
                boosted_conf = min(1.0, best_conf + 0.05)
                winner = (
                    ner_ent if ner_ent.confidence >= existing.confidence
                    else existing
                )
                merged[best_overlap_idx] = DetectedEntity(
                    entity_type=winner.entity_type,
                    text=winner.text,
                    start=winner.start,
                    end=winner.end,
                    confidence=round(boosted_conf, 4),
                    source="hybrid",
                )
                boosted += 1
            else:
                # Disagreement: keep the higher-confidence detection
                if ner_ent.confidence > existing.confidence:
                    merged[best_overlap_idx] = ner_ent
        else:
            # No overlap: NER found something regex missed
            merged.append(ner_ent)

    # Sort by start position, then by longest span first
    merged.sort(key=lambda e: (e.start, -(e.end - e.start)))

    # Final pass: remove any remaining overlaps (keep first = longest)
    deduped: list[DetectedEntity] = []
    last_end = -1
    for ent in merged:
        if ent.start >= last_end:
            deduped.append(ent)
            last_end = ent.end

    return deduped, boosted


class HybridDetectionEngine:
    """
    Combined regex + NER entity detection engine.

    Uses regex patterns for high-precision structured entity
    detection and a fine-tuned ClinicalBERT model for contextual
    entity recognition.  Results are merged with overlap resolution
    and confidence boosting.

    Args:
        ner_engine: An optional :class:`NERDetectionEngine`.  When
            ``None``, the engine falls back to regex-only mode.
        overlap_threshold: Minimum overlap ratio for span merging.
    """

    def __init__(
        self,
        ner_engine: NERDetectionEngine | None = None,
        overlap_threshold: float = 0.5,
    ) -> None:
        self._ner_engine = ner_engine
        self._overlap_threshold = overlap_threshold

    @property
    def has_ner(self) -> bool:
        """Return ``True`` if the NER engine is available and loaded."""
        return (
            self._ner_engine is not None
            and self._ner_engine.is_loaded
        )

    async def detect(
        self,
        text: str,
        *,
        entity_types: Optional[set[str]] = None,
        use_ner: bool = True,
        use_regex: bool = True,
    ) -> DetectionResult:
        """
        Detect PII/PHI entities using the hybrid approach.

        Args:
            text: Raw input text to analyse.
            entity_types: Optional set of entity types to restrict
                detection.  ``None`` means detect all types.
            use_ner: Whether to run the NER engine.
            use_regex: Whether to run the regex engine.

        Returns:
            A :class:`DetectionResult` with merged detections.
        """
        start_time = time.perf_counter()

        regex_entities: list[DetectedEntity] = []
        ner_entities: list[DetectedEntity] = []

        # Run regex detection (synchronous, fast)
        if use_regex:
            regex_entities = detect_with_regex(
                text, entity_types=entity_types,
            )

        # Run NER detection (async, offloaded to thread pool)
        if use_ner and self.has_ner:
            try:
                all_ner = await self._ner_engine.detect(text)  # type: ignore[union-attr]
                if entity_types is not None:
                    ner_entities = [
                        e for e in all_ner
                        if e.entity_type in entity_types
                    ]
                else:
                    ner_entities = all_ner
            except Exception:
                logger.exception(
                    "NER detection failed; falling back to regex-only."
                )
                ner_entities = []

        # Merge results
        if regex_entities and ner_entities:
            merged, boosted = _merge_entities(
                regex_entities,
                ner_entities,
                self._overlap_threshold,
            )
        elif ner_entities:
            merged = sorted(ner_entities, key=lambda e: e.start)
            boosted = 0
        else:
            merged = sorted(regex_entities, key=lambda e: e.start)
            boosted = 0

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return DetectionResult(
            entities=merged,
            regex_count=len(regex_entities),
            ner_count=len(ner_entities),
            boosted_count=boosted,
            detection_time_ms=round(elapsed_ms, 2),
        )
