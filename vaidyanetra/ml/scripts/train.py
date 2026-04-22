"""
Training CLI for the VaidyaNetra NER pipeline.

Launches a complete training experiment from a YAML config file.
Handles model initialisation, data loading, training, evaluation,
model saving, and report generation.

Usage::

    # Train with ClinicalBERT config
    python -m vaidyanetra.ml.scripts.train --config ml/configs/clinical_bert_ner.yaml

    # Train with RoBERTa + 5-fold CV
    python -m vaidyanetra.ml.scripts.train --config ml/configs/roberta_ner.yaml

    # Override seed via CLI
    python -m vaidyanetra.ml.scripts.train --config ml/configs/clinical_bert_ner.yaml --seed 123

    # Override model
    python -m vaidyanetra.ml.scripts.train --config ml/configs/clinical_bert_ner.yaml \\
        --model-name roberta-base
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("vaidyanetra.ml.train")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """
    Parse command-line arguments for the training script.

    Args:
        argv: Argument list.  Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Parsed namespace with all configuration overrides.
    """
    parser = argparse.ArgumentParser(
        description="Train a VaidyaNetra NER model for PII/PHI detection.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a YAML experiment configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the random seed.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Override the model name / HuggingFace identifier.",
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default=None,
        help="Override the training data path.",
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default=None,
        help="Override the validation data path.",
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default=None,
        help="Override the test data path.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override the output directory.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the number of training epochs.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override the learning rate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override the per-device training batch size.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=None,
        help="Override the number of cross-validation folds (0 = no CV).",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=None,
        help="Enable mixed-precision (FP16) training.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """
    Main entry point for the training CLI.

    Loads the config, applies CLI overrides, and runs the trainer.

    Args:
        argv: Optional argument list for testing.

    Returns:
        Exit code: 0 on success, 1 on failure.
    """
    args = parse_args(argv)

    try:
        from vaidyanetra.ml.ner_pipeline.config import NERConfig
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
        from vaidyanetra.ml.ner_pipeline.trainer import NERTrainer

        # Load base config from YAML
        config_path = Path(args.config)
        if not config_path.exists():
            logger.error("Config file not found: %s", config_path)
            return 1

        logger.info("Loading config from %s", config_path)
        config = NERConfig.from_yaml(config_path)

        # Apply CLI overrides
        overrides: dict[str, object] = {}
        if args.seed is not None:
            overrides["seed"] = args.seed
        if args.model_name is not None:
            overrides["model_name"] = args.model_name
        if args.train_file is not None:
            overrides["train_file"] = args.train_file
        if args.val_file is not None:
            overrides["val_file"] = args.val_file
        if args.test_file is not None:
            overrides["test_file"] = args.test_file
        if args.output_dir is not None:
            overrides["output_dir"] = args.output_dir
        if args.epochs is not None:
            overrides["num_train_epochs"] = args.epochs
        if args.learning_rate is not None:
            overrides["learning_rate"] = args.learning_rate
        if args.batch_size is not None:
            overrides["per_device_train_batch_size"] = args.batch_size
        if args.cv_folds is not None:
            overrides["cv_folds"] = args.cv_folds
        if args.fp16 is not None:
            overrides["fp16"] = args.fp16

        if overrides:
            config = config.model_copy(update=overrides)
            logger.info("Applied CLI overrides: %s", list(overrides.keys()))

        logger.info("Experiment: %s", config.experiment_name)
        logger.info("Model: %s", config.model_name)
        logger.info("Output: %s", config.run_output_dir)

        # Verify data files exist
        for label, fpath in [
            ("train", config.train_file),
            ("val", config.val_file),
        ]:
            if not Path(fpath).exists():
                logger.error("%s data file not found: %s", label, fpath)
                return 1

        # Run training
        schema = LabelSchema()
        trainer = NERTrainer(config, schema)
        report = trainer.train()

        logger.info("Training complete.")
        logger.info("Overall F1: %.4f", report.overall_f1)
        logger.info("Overall Precision: %.4f", report.overall_precision)
        logger.info("Overall Recall: %.4f", report.overall_recall)
        logger.info("\n%s", report.classification_report_text)

        return 0

    except KeyboardInterrupt:
        logger.warning("Training interrupted by user.")
        return 130
    except Exception:
        logger.exception("Training failed with an unexpected error.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
