"""
Error-analysis utilities for the VaidyaNetra NER pipeline.

Provides tools for understanding model failures after evaluation:

* **Confusion analysis** -- Which entity types are most commonly
  confused with each other.
* **False positive / negative enumeration** -- List specific spans
  the model got wrong for manual review.
* **Per-sentence error rate** -- Identify the hardest sentences.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

logger = logging.getLogger(__name__)


@dataclass
class SpanError:
    """
    A single entity-span error made by the model.

    Attributes:
        sentence_idx: Index of the sentence in the evaluation set.
        tokens: The token strings involved in the span.
        gold_type: The ground-truth entity type (``None`` for false
            positives).
        pred_type: The predicted entity type (``None`` for false
            negatives).
        gold_labels: Ground-truth BIO label sequence for the span.
        pred_labels: Predicted BIO label sequence for the span.
        error_kind: ``"false_positive"``, ``"false_negative"``, or
            ``"type_mismatch"``.
    """

    sentence_idx: int
    tokens: list[str]
    gold_type: str | None
    pred_type: str | None
    gold_labels: list[str]
    pred_labels: list[str]
    error_kind: str


@dataclass
class ErrorAnalysisReport:
    """
    Aggregate error analysis across an evaluation set.

    Attributes:
        total_errors: Total number of span-level errors.
        false_positives: Count of spurious entity predictions.
        false_negatives: Count of missed gold entities.
        type_mismatches: Count of correct span boundaries but
            wrong entity type.
        confusion_matrix: Mapping from ``(gold_type, pred_type)``
            pairs to their counts.
        errors: Full list of individual span errors.
        hardest_sentences: Indices of sentences with the most errors,
            sorted descending.
    """

    total_errors: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    type_mismatches: int = 0
    confusion_matrix: dict[str, dict[str, int]] = field(default_factory=dict)
    errors: list[SpanError] = field(default_factory=list)
    hardest_sentences: list[tuple[int, int]] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        """
        Save the error analysis to a JSON file.

        Args:
            path: Destination file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        serialisable_errors = [
            {
                "sentence_idx": e.sentence_idx,
                "tokens": e.tokens,
                "gold_type": e.gold_type,
                "pred_type": e.pred_type,
                "gold_labels": e.gold_labels,
                "pred_labels": e.pred_labels,
                "error_kind": e.error_kind,
            }
            for e in self.errors
        ]

        payload = {
            "total_errors": self.total_errors,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "type_mismatches": self.type_mismatches,
            "confusion_matrix": self.confusion_matrix,
            "hardest_sentences": self.hardest_sentences[:20],
            "sample_errors": serialisable_errors[:50],
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("Error analysis saved to %s", path)


def _extract_spans(
    labels: list[str],
    schema: LabelSchema,
) -> list[tuple[str, int, int]]:
    """
    Extract ``(entity_type, start_idx, end_idx)`` spans from BIO labels.

    Args:
        labels: Sequence of BIO label strings.
        schema: Label schema for tag parsing.

    Returns:
        List of ``(entity_type, start, end)`` tuples where ``end`` is
        exclusive.
    """
    spans: list[tuple[str, int, int]] = []
    current_type: str | None = None
    current_start: int = 0

    for idx, label in enumerate(labels):
        if schema.is_begin(label):
            if current_type is not None:
                spans.append((current_type, current_start, idx))
            current_type = schema.get_entity_type(label)
            current_start = idx
        elif schema.is_inside(label):
            inside_type = schema.get_entity_type(label)
            if inside_type != current_type:
                if current_type is not None:
                    spans.append((current_type, current_start, idx))
                current_type = None
        else:
            if current_type is not None:
                spans.append((current_type, current_start, idx))
                current_type = None

    if current_type is not None:
        spans.append((current_type, current_start, len(labels)))

    return spans


def run_error_analysis(
    true_labels: list[list[str]],
    pred_labels: list[list[str]],
    tokens: list[list[str]] | None = None,
    schema: LabelSchema | None = None,
) -> ErrorAnalysisReport:
    """
    Run a detailed error analysis comparing predicted and gold labels.

    Identifies false positives, false negatives, and type mismatches
    at the entity-span level.

    Args:
        true_labels: Ground-truth BIO labels per sentence.
        pred_labels: Predicted BIO labels per sentence.
        tokens: Optional token strings per sentence (for error context).
        schema: Label schema.  Uses the default if ``None``.

    Returns:
        An :class:`ErrorAnalysisReport` with all error details.
    """
    schema = schema or LabelSchema()
    errors: list[SpanError] = []
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    sent_error_counts: Counter[int] = Counter()

    for sent_idx, (gold_seq, pred_seq) in enumerate(zip(true_labels, pred_labels)):
        gold_spans = set(_extract_spans(gold_seq, schema))
        pred_spans = set(_extract_spans(pred_seq, schema))

        sent_tokens = tokens[sent_idx] if tokens else [f"t{i}" for i in range(len(gold_seq))]

        # False negatives: in gold but not in pred
        for g_type, g_start, g_end in gold_spans - pred_spans:
            # Check for type mismatch (same boundaries, different type)
            matching_boundary = [
                (p_type, p_start, p_end)
                for p_type, p_start, p_end in pred_spans
                if p_start == g_start and p_end == g_end and p_type != g_type
            ]
            if matching_boundary:
                p_type = matching_boundary[0][0]
                confusion[g_type][p_type] += 1
                errors.append(SpanError(
                    sentence_idx=sent_idx,
                    tokens=sent_tokens[g_start:g_end],
                    gold_type=g_type,
                    pred_type=p_type,
                    gold_labels=gold_seq[g_start:g_end],
                    pred_labels=pred_seq[g_start:g_end],
                    error_kind="type_mismatch",
                ))
            else:
                errors.append(SpanError(
                    sentence_idx=sent_idx,
                    tokens=sent_tokens[g_start:g_end],
                    gold_type=g_type,
                    pred_type=None,
                    gold_labels=gold_seq[g_start:g_end],
                    pred_labels=pred_seq[g_start:g_end],
                    error_kind="false_negative",
                ))
            sent_error_counts[sent_idx] += 1

        # False positives: in pred but not in gold
        for p_type, p_start, p_end in pred_spans - gold_spans:
            matching_boundary = [
                (g_type, g_start, g_end)
                for g_type, g_start, g_end in gold_spans
                if g_start == p_start and g_end == p_end and g_type != p_type
            ]
            if not matching_boundary:
                errors.append(SpanError(
                    sentence_idx=sent_idx,
                    tokens=sent_tokens[p_start:p_end],
                    gold_type=None,
                    pred_type=p_type,
                    gold_labels=gold_seq[p_start:p_end],
                    pred_labels=pred_seq[p_start:p_end],
                    error_kind="false_positive",
                ))
                sent_error_counts[sent_idx] += 1

    fp_count = sum(1 for e in errors if e.error_kind == "false_positive")
    fn_count = sum(1 for e in errors if e.error_kind == "false_negative")
    tm_count = sum(1 for e in errors if e.error_kind == "type_mismatch")

    hardest = sent_error_counts.most_common(20)

    return ErrorAnalysisReport(
        total_errors=len(errors),
        false_positives=fp_count,
        false_negatives=fn_count,
        type_mismatches=tm_count,
        confusion_matrix={
            k: dict(v) for k, v in confusion.items()
        },
        errors=errors,
        hardest_sentences=hardest,
    )
