"""
Entity-level evaluation metrics for the VaidyaNetra NER pipeline.

Implements strict entity-level precision, recall, and F1 scoring using
the ``seqeval`` library, which is the standard for NER evaluation.
Also provides a custom metric computation function compatible with the
HuggingFace Trainer ``compute_metrics`` callback.

Strict evaluation
-----------------
An entity is considered correct only when **both** its type and its
exact span boundaries match the gold annotation.  Partial overlaps
are counted as errors.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from seqeval.scheme import IOB2

from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

logger = logging.getLogger(__name__)


# ── Per-entity result container ──────────────────────────────────────


@dataclass
class EntityTypeResult:
    """
    Evaluation metrics for a single entity type.

    Attributes:
        entity_type: The entity type name (e.g. ``"AADHAAR"``).
        precision: Fraction of predicted entities that are correct.
        recall: Fraction of gold entities that were found.
        f1: Harmonic mean of precision and recall.
        support: Number of gold entities of this type.
    """

    entity_type: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class EvaluationReport:
    """
    Complete evaluation report across all entity types.

    Attributes:
        overall_precision: Micro-averaged precision.
        overall_recall: Micro-averaged recall.
        overall_f1: Micro-averaged F1.
        per_entity: List of per-entity-type results.
        classification_report_text: Full ``seqeval`` classification
            report as a formatted string.
    """

    overall_precision: float
    overall_recall: float
    overall_f1: float
    per_entity: list[EntityTypeResult] = field(default_factory=list)
    classification_report_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialise the report to a flat dictionary for logging."""
        result: dict[str, Any] = {
            "overall_precision": round(self.overall_precision, 4),
            "overall_recall": round(self.overall_recall, 4),
            "overall_f1": round(self.overall_f1, 4),
        }
        for entity_result in self.per_entity:
            prefix = entity_result.entity_type
            result[f"{prefix}_precision"] = round(entity_result.precision, 4)
            result[f"{prefix}_recall"] = round(entity_result.recall, 4)
            result[f"{prefix}_f1"] = round(entity_result.f1, 4)
            result[f"{prefix}_support"] = entity_result.support
        return result

    def save(self, path: str | Path) -> None:
        """
        Save the evaluation report to a JSON file.

        Args:
            path: Destination file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["classification_report"] = self.classification_report_text
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("Evaluation report saved to %s", path)


# ── Main metrics class ───────────────────────────────────────────────


class EntityMetrics:
    """
    Entity-level NER evaluation using ``seqeval``.

    Provides:

    * A ``compute_metrics`` callable for the HuggingFace Trainer.
    * A standalone ``evaluate`` method for post-hoc evaluation.
    * Detailed per-entity-type breakdowns.

    Args:
        schema: The BIO label schema used for decoding predictions.

    Example::

        schema = LabelSchema()
        metrics = EntityMetrics(schema)

        # Use with HuggingFace Trainer
        trainer = Trainer(
            ...,
            compute_metrics=metrics.compute_metrics,
        )

        # Standalone evaluation
        report = metrics.evaluate(true_labels, pred_labels)
        print(report.classification_report_text)
    """

    def __init__(self, schema: LabelSchema) -> None:
        self._schema = schema

    def compute_metrics(
        self,
        eval_preds: tuple[np.ndarray, np.ndarray],
    ) -> dict[str, float]:
        """
        HuggingFace Trainer ``compute_metrics`` callback.

        Decodes integer predictions and labels back to BIO strings,
        filters out ``-100`` padding positions, and computes strict
        entity-level F1.

        Args:
            eval_preds: A 2-tuple of ``(predictions, labels)`` where
                predictions has shape ``(batch, seq_len, num_labels)``
                (logits) or ``(batch, seq_len)`` (argmax'ed IDs), and
                labels has shape ``(batch, seq_len)``.

        Returns:
            A dictionary of metric name → value pairs.
        """
        raw_predictions, raw_labels = eval_preds

        # If predictions are logits, take argmax
        if raw_predictions.ndim == 3:
            predictions = np.argmax(raw_predictions, axis=-1)
        else:
            predictions = raw_predictions

        true_labels: list[list[str]] = []
        pred_labels: list[list[str]] = []

        for pred_seq, label_seq in zip(predictions, raw_labels):
            true_sent: list[str] = []
            pred_sent: list[str] = []

            for pred_id, label_id in zip(pred_seq, label_seq):
                # Skip special tokens and padding (label == -100)
                if label_id == -100:
                    continue

                true_label = self._schema.id_to_label.get(int(label_id), "O")
                pred_label = self._schema.id_to_label.get(int(pred_id), "O")
                true_sent.append(true_label)
                pred_sent.append(pred_label)

            true_labels.append(true_sent)
            pred_labels.append(pred_sent)

        report = self._compute_report(true_labels, pred_labels)
        return report.to_dict()

    def evaluate(
        self,
        true_labels: list[list[str]],
        pred_labels: list[list[str]],
    ) -> EvaluationReport:
        """
        Compute entity-level metrics from BIO label sequences.

        Args:
            true_labels: Ground-truth BIO labels, one list per sentence.
            pred_labels: Predicted BIO labels, one list per sentence.

        Returns:
            A full :class:`EvaluationReport`.
        """
        return self._compute_report(true_labels, pred_labels)

    def _compute_report(
        self,
        true_labels: list[list[str]],
        pred_labels: list[list[str]],
    ) -> EvaluationReport:
        """Build an EvaluationReport from true/predicted BIO sequences."""
        overall_p = precision_score(true_labels, pred_labels, mode="strict", scheme=IOB2)
        overall_r = recall_score(true_labels, pred_labels, mode="strict", scheme=IOB2)
        overall_f = f1_score(true_labels, pred_labels, mode="strict", scheme=IOB2)

        report_text = classification_report(
            true_labels,
            pred_labels,
            mode="strict",
            scheme=IOB2,
            digits=4,
        )

        per_entity = self._per_entity_metrics(true_labels, pred_labels)

        return EvaluationReport(
            overall_precision=overall_p,
            overall_recall=overall_r,
            overall_f1=overall_f,
            per_entity=per_entity,
            classification_report_text=report_text,
        )

    def _per_entity_metrics(
        self,
        true_labels: list[list[str]],
        pred_labels: list[list[str]],
    ) -> list[EntityTypeResult]:
        """Compute per-entity-type P/R/F1 using seqeval."""
        report_dict: dict[str, Any] = {}
        try:
            raw_report = classification_report(
                true_labels,
                pred_labels,
                mode="strict",
                scheme=IOB2,
                output_dict=True,
                digits=4,
            )
            report_dict = raw_report
        except Exception:
            logger.warning(
                "Per-entity classification report failed; "
                "returning empty per-entity results.",
                exc_info=True,
            )

        results: list[EntityTypeResult] = []
        for entity_type in self._schema.entity_types:
            if entity_type in report_dict:
                entry = report_dict[entity_type]
                results.append(EntityTypeResult(
                    entity_type=entity_type,
                    precision=entry.get("precision", 0.0),
                    recall=entry.get("recall", 0.0),
                    f1=entry.get("f1-score", 0.0),
                    support=entry.get("support", 0),
                ))
            else:
                results.append(EntityTypeResult(
                    entity_type=entity_type,
                    precision=0.0,
                    recall=0.0,
                    f1=0.0,
                    support=0,
                ))

        return results
