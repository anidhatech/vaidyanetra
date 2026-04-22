"""
Evaluation CLI for the VaidyaNetra NER pipeline.

Loads a trained checkpoint and evaluates it against a CoNLL test file,
producing a full metrics report and error analysis.

Usage::

    python -m vaidyanetra.ml.scripts.evaluate \\
        --checkpoint outputs/clinicalbert-ner-v1/best-model \\
        --test-file data/test.conll \\
        --output-dir outputs/clinicalbert-ner-v1/eval
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("vaidyanetra.ml.evaluate")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """
    Parse command-line arguments.

    Args:
        argv: Argument list.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate a trained VaidyaNetra NER model.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained model checkpoint directory.",
    )
    parser.add_argument(
        "--test-file",
        type=str,
        required=True,
        help="Path to the CoNLL test data file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eval_output",
        help="Directory to save the evaluation report.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=512,
        help="Maximum sequence length.",
    )
    parser.add_argument(
        "--error-analysis",
        action="store_true",
        default=False,
        help="Run detailed error analysis.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """
    Evaluate a trained model and produce reports.

    Args:
        argv: Optional argument list.

    Returns:
        Exit code: 0 on success, 1 on failure.
    """
    args = parse_args(argv)

    try:
        from vaidyanetra.ml.ner_pipeline.data_loader import CoNLLDataLoader
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
        from vaidyanetra.ml.ner_pipeline.metrics import EntityMetrics

        checkpoint_path = Path(args.checkpoint)
        test_file = Path(args.test_file)
        output_dir = Path(args.output_dir)

        if not checkpoint_path.exists():
            logger.error("Checkpoint not found: %s", checkpoint_path)
            return 1
        if not test_file.exists():
            logger.error("Test file not found: %s", test_file)
            return 1

        output_dir.mkdir(parents=True, exist_ok=True)

        # Load model and tokenizer
        logger.info("Loading model from %s", checkpoint_path)
        model = AutoModelForTokenClassification.from_pretrained(
            str(checkpoint_path),
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(checkpoint_path),
            use_fast=True,
        )

        schema = LabelSchema()
        metrics = EntityMetrics(schema)

        # Load test data
        logger.info("Loading test data from %s", test_file)
        loader = CoNLLDataLoader(
            tokenizer, schema, max_seq_length=args.max_seq_length,
        )
        test_ds = loader.load(test_file)

        # Log distribution
        dist = loader.report_distribution(test_file)
        logger.info("Test data distribution: %s", json.dumps(dist, indent=2))

        # Run evaluation
        logger.info("Running evaluation...")
        data_collator = DataCollatorForTokenClassification(
            tokenizer=tokenizer,
            padding=True,
        )

        eval_trainer = Trainer(
            model=model,
            data_collator=data_collator,
            tokenizer=tokenizer,
            compute_metrics=metrics.compute_metrics,
        )

        predictions_output = eval_trainer.predict(test_ds)
        raw_preds = predictions_output.predictions
        raw_labels = predictions_output.label_ids

        if raw_preds.ndim == 3:
            pred_ids = np.argmax(raw_preds, axis=-1)
        else:
            pred_ids = raw_preds

        # Decode to BIO strings
        true_labels: list[list[str]] = []
        pred_labels: list[list[str]] = []

        for pred_seq, label_seq in zip(pred_ids, raw_labels):
            true_sent: list[str] = []
            pred_sent: list[str] = []
            for pid, lid in zip(pred_seq, label_seq):
                if lid == -100:
                    continue
                true_sent.append(schema.id_to_label.get(int(lid), "O"))
                pred_sent.append(schema.id_to_label.get(int(pid), "O"))
            true_labels.append(true_sent)
            pred_labels.append(pred_sent)

        # Compute metrics
        report = metrics.evaluate(true_labels, pred_labels)
        report.save(output_dir / "evaluation_report.json")

        logger.info("Overall F1: %.4f", report.overall_f1)
        logger.info("Overall Precision: %.4f", report.overall_precision)
        logger.info("Overall Recall: %.4f", report.overall_recall)
        logger.info("\n%s", report.classification_report_text)

        # Optional error analysis
        if args.error_analysis:
            logger.info("Running error analysis...")
            from vaidyanetra.ml.evaluation.error_analysis import run_error_analysis

            error_report = run_error_analysis(
                true_labels, pred_labels, schema=schema,
            )
            error_report.save(output_dir / "error_analysis.json")
            logger.info(
                "Error analysis: %d total errors "
                "(%d FP, %d FN, %d type mismatches)",
                error_report.total_errors,
                error_report.false_positives,
                error_report.false_negatives,
                error_report.type_mismatches,
            )

        return 0

    except Exception:
        logger.exception("Evaluation failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
