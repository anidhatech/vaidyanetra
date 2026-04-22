"""
Experiment configuration for the VaidyaNetra NER pipeline.

All hyperparameters, paths, and runtime flags are captured in a single
Pydantic model so that every training run is fully reproducible.  The
config can be loaded from a YAML file or constructed programmatically.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class NERConfig(BaseModel):
    """
    Complete configuration for a single NER training experiment.

    Attributes:
        experiment_name: Human-readable experiment identifier used in
            logging and as the output directory suffix.
        seed: Global random seed for NumPy, PyTorch, and HuggingFace
            Trainer to ensure reproducibility.

        model_name: HuggingFace Hub model identifier or local path.
            Recommended: ``"emilyalsentzer/Bio_ClinicalBERT"`` for
            biomedical text or ``"roberta-base"`` for general text.
        max_seq_length: Maximum number of WordPiece/BPE tokens per
            input sequence.  Sequences longer than this are truncated
            with stride-based overlap.
        doc_stride: Number of overlapping tokens when splitting long
            documents into windows.

        train_file: Path to the CoNLL-format training data file.
        val_file: Path to the CoNLL-format validation data file.
        test_file: Path to the CoNLL-format test data file.
        output_dir: Directory where checkpoints, logs, and the final
            model are saved.
        cache_dir: HuggingFace cache directory for downloaded models
            and tokenisers.

        num_train_epochs: Total number of training epochs.
        per_device_train_batch_size: Training batch size per GPU/CPU.
        per_device_eval_batch_size: Evaluation batch size per GPU/CPU.
        gradient_accumulation_steps: Number of forward passes before
            a single optimiser step (effective batch size multiplier).
        learning_rate: Peak learning rate for the AdamW optimiser.
        weight_decay: L2 regularisation coefficient.
        warmup_ratio: Fraction of total training steps used for
            linear learning-rate warmup.
        lr_scheduler_type: Learning rate scheduler name (e.g.
            ``"cosine"``, ``"linear"``).

        fp16: Enable mixed-precision (FP16) training on CUDA devices.
        dataloader_num_workers: Number of worker processes for the
            PyTorch DataLoader.

        logging_steps: Log training loss every N optimiser steps.
        eval_steps: Run evaluation every N optimiser steps.
        save_steps: Save a checkpoint every N optimiser steps.
        save_total_limit: Maximum number of checkpoints to retain on
            disk (oldest are deleted first).
        metric_for_best_model: Metric used by the ``EarlyStoppingCallback``
            and for selecting the best checkpoint.
        early_stopping_patience: Number of evaluations without improvement
            before training is stopped.  Set to ``0`` to disable.

        label_all_tokens: If ``True``, assign a label to every sub-word
            token; if ``False``, only the first sub-word of each word
            receives a label and the rest are set to ``-100``.
        return_entity_level_metrics: Include per-entity-type precision,
            recall, and F1 in the evaluation output.

        cv_folds: Number of folds for stratified cross-validation.
            Set to ``0`` or ``1`` to skip cross-validation and use a
            simple train/val/test split.
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_default=True,
    )

    # ── Experiment identity ───────────────────────────────────────
    experiment_name: str = Field(
        default="vaidyanetra-ner-v1",
        description="Experiment name for logging and output directories.",
    )
    seed: int = Field(default=42, ge=0, description="Global random seed.")

    # ── Model ─────────────────────────────────────────────────────
    model_name: str = Field(
        default="emilyalsentzer/Bio_ClinicalBERT",
        description="HuggingFace model identifier or local path.",
    )
    max_seq_length: int = Field(
        default=512,
        ge=32,
        le=2048,
        description="Maximum token sequence length.",
    )
    doc_stride: int = Field(
        default=128,
        ge=0,
        description="Overlap stride for long-document windowing.",
    )

    # ── Data paths ────────────────────────────────────────────────
    train_file: str = Field(
        default="data/train.conll",
        description="Path to CoNLL training file.",
    )
    val_file: str = Field(
        default="data/val.conll",
        description="Path to CoNLL validation file.",
    )
    test_file: str = Field(
        default="data/test.conll",
        description="Path to CoNLL test file.",
    )
    output_dir: str = Field(
        default="outputs",
        description="Root directory for experiment outputs.",
    )
    cache_dir: Optional[str] = Field(
        default=None,
        description="HuggingFace model cache directory.",
    )

    # ── Training hyper-parameters ─────────────────────────────────
    num_train_epochs: int = Field(default=10, ge=1)
    per_device_train_batch_size: int = Field(default=16, ge=1)
    per_device_eval_batch_size: int = Field(default=32, ge=1)
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=2e-5, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    warmup_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    lr_scheduler_type: str = Field(default="cosine")

    # ── Hardware ──────────────────────────────────────────────────
    fp16: bool = Field(default=False, description="Use mixed-precision training.")
    dataloader_num_workers: int = Field(default=4, ge=0)

    # ── Logging / checkpointing ───────────────────────────────────
    logging_steps: int = Field(default=50, ge=1)
    eval_steps: int = Field(default=200, ge=1)
    save_steps: int = Field(default=200, ge=1)
    save_total_limit: int = Field(default=3, ge=1)
    metric_for_best_model: str = Field(default="overall_f1")
    early_stopping_patience: int = Field(
        default=5,
        ge=0,
        description="0 disables early stopping.",
    )

    # ── Label strategy ────────────────────────────────────────────
    label_all_tokens: bool = Field(
        default=False,
        description="Assign labels to all sub-word tokens.",
    )
    return_entity_level_metrics: bool = Field(
        default=True,
        description="Include per-entity metrics in eval output.",
    )

    # ── Cross-validation ──────────────────────────────────────────
    cv_folds: int = Field(
        default=0,
        ge=0,
        description="Number of CV folds (0 = no CV).",
    )

    # ── Validators ────────────────────────────────────────────────

    @field_validator("lr_scheduler_type")
    @classmethod
    def _validate_scheduler(cls, value: str) -> str:
        """Ensure the scheduler type is one supported by HuggingFace."""
        allowed = {
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
            "constant",
            "constant_with_warmup",
            "inverse_sqrt",
            "reduce_lr_on_plateau",
        }
        if value not in allowed:
            raise ValueError(
                f"lr_scheduler_type must be one of {sorted(allowed)}, got '{value}'."
            )
        return value

    # ── Serialisation helpers ─────────────────────────────────────

    @property
    def run_output_dir(self) -> Path:
        """Return the fully qualified output directory for this run."""
        return Path(self.output_dir) / self.experiment_name

    def to_yaml(self, path: str | Path) -> None:
        """
        Serialise the configuration to a YAML file.

        Args:
            path: Destination file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.dump(
                self.model_dump(mode="json"),
                fh,
                default_flow_style=False,
                sort_keys=False,
            )

    @classmethod
    def from_yaml(cls, path: str | Path) -> NERConfig:
        """
        Load a configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            A validated :class:`NERConfig` instance.

        Raises:
            FileNotFoundError: If *path* does not exist.
            ValidationError: If the YAML content is invalid.
        """
        path = Path(path)
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        return cls(**raw)

    def to_json(self, path: str | Path) -> None:
        """
        Serialise the configuration to a JSON file.

        Args:
            path: Destination file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.model_dump(mode="json"), fh, indent=2)
