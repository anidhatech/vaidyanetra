"""
Training orchestrator for the VaidyaNetra NER pipeline.

Wraps the HuggingFace ``Trainer`` with VaidyaNetra-specific
configuration, metric computation, early stopping, and stratified
cross-validation support.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

from vaidyanetra.ml.ner_pipeline.config import NERConfig
from vaidyanetra.ml.ner_pipeline.data_loader import (
    CoNLLDataLoader,
    parse_conll_file,
)
from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
from vaidyanetra.ml.ner_pipeline.metrics import EntityMetrics, EvaluationReport
from vaidyanetra.ml.ner_pipeline.model import NERModelManager

logger = logging.getLogger(__name__)


def _set_global_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility across all libraries.

    Args:
        seed: The random seed value.
    """
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Stratified cross-validation splitter ──────────────────────────────


def stratified_kfold_sentences(
    sentences: list[dict[str, list[Any]]],
    n_folds: int,
    schema: LabelSchema,
    seed: int = 42,
) -> list[tuple[list[dict[str, list[Any]]], list[dict[str, list[Any]]]]]:
    """
    Split sentences into stratified K-fold train/val pairs.

    Stratification is based on the *primary entity type* present in
    each sentence.  Sentences with no entities are assigned the
    stratum ``"O_only"``.  This ensures each fold sees a
    representative distribution of entity types.

    Args:
        sentences: List of parsed sentence dictionaries.
        n_folds: Number of cross-validation folds.
        schema: Label schema for entity-type extraction.
        seed: Random seed for shuffling.

    Returns:
        A list of ``(train_sentences, val_sentences)`` tuples, one
        per fold.
    """
    # Assign each sentence a stratum based on its dominant entity type
    strata: dict[str, list[int]] = {}
    for idx, sent in enumerate(sentences):
        entity_types: list[str] = []
        for tag in sent["ner_tags"]:
            etype = schema.get_entity_type(tag)
            if etype:
                entity_types.append(etype)

        if entity_types:
            counter = Counter(entity_types)
            primary = counter.most_common(1)[0][0]
        else:
            primary = "O_only"

        strata.setdefault(primary, []).append(idx)

    rng = np.random.RandomState(seed)
    for indices in strata.values():
        rng.shuffle(indices)

    # Distribute sentence indices across folds round-robin within strata
    fold_indices: list[list[int]] = [[] for _ in range(n_folds)]
    for indices in strata.values():
        for i, idx in enumerate(indices):
            fold_indices[i % n_folds].append(idx)

    # Build train/val pairs
    folds: list[tuple[list[dict[str, list[Any]]], list[dict[str, list[Any]]]]] = []
    for fold_id in range(n_folds):
        val_ids = set(fold_indices[fold_id])
        train_sents = [s for i, s in enumerate(sentences) if i not in val_ids]
        val_sents = [sentences[i] for i in fold_indices[fold_id]]
        folds.append((train_sents, val_sents))
        logger.info(
            "Fold %d/%d: train=%d sentences, val=%d sentences",
            fold_id + 1, n_folds, len(train_sents), len(val_sents),
        )

    return folds


# ── Main trainer class ───────────────────────────────────────────────


class NERTrainer:
    """
    High-level training orchestrator for the VaidyaNetra NER model.

    Handles:

    * Reproducible seed setting.
    * Model and tokeniser initialisation.
    * Data loading and tokenisation.
    * HuggingFace Trainer configuration.
    * Optional stratified K-fold cross-validation.
    * Model saving with label schema metadata.
    * Evaluation report generation.

    Args:
        config: Complete experiment configuration.
        schema: BIO label schema.

    Example::

        config = NERConfig.from_yaml("configs/experiment.yaml")
        schema = LabelSchema()
        trainer = NERTrainer(config, schema)
        report = trainer.train()
        print(report.classification_report_text)
    """

    def __init__(
        self,
        config: NERConfig,
        schema: LabelSchema | None = None,
    ) -> None:
        self._config = config
        self._schema = schema or LabelSchema()
        self._metrics = EntityMetrics(self._schema)

    def train(self) -> EvaluationReport:
        """
        Execute the full training pipeline.

        If ``config.cv_folds > 1``, runs stratified cross-validation
        and returns the averaged metrics.  Otherwise, runs a single
        train/eval cycle and returns the evaluation report.

        Returns:
            An :class:`EvaluationReport` from the best model or the
            cross-validation average.
        """
        _set_global_seed(self._config.seed)
        output_dir = self._config.run_output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save the config for reproducibility
        self._config.to_yaml(output_dir / "config.yaml")
        logger.info(
            "Starting experiment '%s' (output: %s)",
            self._config.experiment_name, output_dir,
        )

        if self._config.cv_folds > 1:
            return self._train_cross_validation()
        return self._train_single()

    def _train_single(self) -> EvaluationReport:
        """Run a single train/eval cycle."""
        config = self._config
        manager = NERModelManager(
            config.model_name, self._schema, config.cache_dir,
        )
        model, tokenizer = manager.load()

        loader = CoNLLDataLoader(
            tokenizer,
            self._schema,
            max_seq_length=config.max_seq_length,
            label_all_tokens=config.label_all_tokens,
            doc_stride=config.doc_stride,
        )

        # Log data distribution
        for split_name, split_path in [
            ("train", config.train_file),
            ("val", config.val_file),
        ]:
            if Path(split_path).exists():
                dist = loader.report_distribution(split_path)
                logger.info("%s data: %s", split_name, json.dumps(dist, indent=2))

        datasets = loader.load_splits(
            config.train_file,
            config.val_file,
            config.test_file if Path(config.test_file).exists() else None,
        )

        hf_trainer = self._build_trainer(model, tokenizer, datasets)

        logger.info("Starting training...")
        hf_trainer.train()

        # Evaluate on validation set
        logger.info("Evaluating on validation set...")
        eval_results = hf_trainer.evaluate()
        logger.info("Validation metrics: %s", json.dumps(eval_results, indent=2))

        # Evaluate on test set if available
        if "test" in datasets:
            logger.info("Evaluating on test set...")
            test_results = hf_trainer.evaluate(eval_dataset=datasets["test"])
            logger.info("Test metrics: %s", json.dumps(test_results, indent=2))

        # Save best model
        best_model_dir = config.run_output_dir / "best-model"
        manager.save(model, tokenizer, best_model_dir)
        logger.info("Best model saved to %s", best_model_dir)

        # Build and save evaluation report
        report = self._evaluate_final(model, tokenizer, datasets)
        report.save(config.run_output_dir / "evaluation_report.json")

        return report

    def _train_cross_validation(self) -> EvaluationReport:
        """Run stratified K-fold cross-validation."""
        config = self._config
        n_folds = config.cv_folds

        logger.info("Starting %d-fold cross-validation...", n_folds)

        # Parse all training sentences
        all_sentences = parse_conll_file(config.train_file, self._schema)
        folds = stratified_kfold_sentences(
            all_sentences, n_folds, self._schema, seed=config.seed,
        )

        fold_reports: list[EvaluationReport] = []

        for fold_idx, (train_sents, val_sents) in enumerate(folds):
            fold_name = f"fold-{fold_idx + 1}"
            logger.info("=" * 60)
            logger.info("FOLD %d/%d", fold_idx + 1, n_folds)
            logger.info("=" * 60)

            # Fresh model for each fold
            manager = NERModelManager(
                config.model_name, self._schema, config.cache_dir,
            )
            model, tokenizer = manager.load()

            loader = CoNLLDataLoader(
                tokenizer,
                self._schema,
                max_seq_length=config.max_seq_length,
                label_all_tokens=config.label_all_tokens,
                doc_stride=config.doc_stride,
            )

            train_ds = loader.load_from_sentences(train_sents)
            val_ds = loader.load_from_sentences(val_sents)

            fold_datasets = DatasetDict({
                "train": train_ds,
                "validation": val_ds,
            })

            fold_output = config.run_output_dir / fold_name
            fold_config = config.model_copy(
                update={"output_dir": str(fold_output)},
            )

            hf_trainer = self._build_trainer(
                model, tokenizer, fold_datasets, output_override=fold_output,
            )
            hf_trainer.train()

            fold_report = self._evaluate_final(model, tokenizer, fold_datasets)
            fold_report.save(fold_output / "evaluation_report.json")
            fold_reports.append(fold_report)

            logger.info(
                "Fold %d F1: %.4f",
                fold_idx + 1, fold_report.overall_f1,
            )

        # Aggregate cross-validation results
        avg_report = self._aggregate_cv_reports(fold_reports)
        avg_report.save(config.run_output_dir / "cv_aggregated_report.json")

        logger.info(
            "Cross-validation complete. Mean F1: %.4f (±%.4f)",
            avg_report.overall_f1,
            np.std([r.overall_f1 for r in fold_reports]),
        )

        return avg_report

    def _build_trainer(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        datasets: DatasetDict,
        output_override: Path | None = None,
    ) -> Trainer:
        """Construct a HuggingFace Trainer with VaidyaNetra settings."""
        config = self._config
        output_dir = output_override or config.run_output_dir

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=config.num_train_epochs,
            per_device_train_batch_size=config.per_device_train_batch_size,
            per_device_eval_batch_size=config.per_device_eval_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            warmup_ratio=config.warmup_ratio,
            lr_scheduler_type=config.lr_scheduler_type,
            fp16=config.fp16,
            dataloader_num_workers=config.dataloader_num_workers,
            logging_steps=config.logging_steps,
            eval_strategy="steps",
            eval_steps=config.eval_steps,
            save_strategy="steps",
            save_steps=config.save_steps,
            save_total_limit=config.save_total_limit,
            load_best_model_at_end=True,
            metric_for_best_model=config.metric_for_best_model,
            greater_is_better=True,
            seed=config.seed,
            report_to="none",
            remove_unused_columns=False,
        )

        data_collator = DataCollatorForTokenClassification(
            tokenizer=tokenizer,
            padding=True,
        )

        callbacks = []
        if config.early_stopping_patience > 0:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=config.early_stopping_patience,
                )
            )

        return Trainer(
            model=model,
            args=training_args,
            train_dataset=datasets["train"],
            eval_dataset=datasets["validation"],
            data_collator=data_collator,
            tokenizer=tokenizer,
            compute_metrics=self._metrics.compute_metrics,
            callbacks=callbacks,
        )

    def _evaluate_final(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        datasets: DatasetDict,
    ) -> EvaluationReport:
        """Run inference on the val set and produce a full report."""
        eval_ds = datasets.get("test", datasets["validation"])

        data_collator = DataCollatorForTokenClassification(
            tokenizer=tokenizer,
            padding=True,
        )

        eval_trainer = Trainer(
            model=model,
            data_collator=data_collator,
            tokenizer=tokenizer,
            compute_metrics=self._metrics.compute_metrics,
        )

        predictions_output = eval_trainer.predict(eval_ds)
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
                true_sent.append(self._schema.id_to_label.get(int(lid), "O"))
                pred_sent.append(self._schema.id_to_label.get(int(pid), "O"))
            true_labels.append(true_sent)
            pred_labels.append(pred_sent)

        return self._metrics.evaluate(true_labels, pred_labels)

    def _aggregate_cv_reports(
        self,
        reports: list[EvaluationReport],
    ) -> EvaluationReport:
        """Average metrics across cross-validation folds."""
        n = len(reports)
        avg_p = sum(r.overall_precision for r in reports) / n
        avg_r = sum(r.overall_recall for r in reports) / n
        avg_f = sum(r.overall_f1 for r in reports) / n

        # Per-entity averages
        from vaidyanetra.ml.ner_pipeline.metrics import EntityTypeResult

        entity_avgs: dict[str, dict[str, float]] = {}
        for report in reports:
            for entity_result in report.per_entity:
                key = entity_result.entity_type
                if key not in entity_avgs:
                    entity_avgs[key] = {
                        "precision": 0.0,
                        "recall": 0.0,
                        "f1": 0.0,
                        "support": 0.0,
                    }
                entity_avgs[key]["precision"] += entity_result.precision
                entity_avgs[key]["recall"] += entity_result.recall
                entity_avgs[key]["f1"] += entity_result.f1
                entity_avgs[key]["support"] += entity_result.support

        per_entity: list[EntityTypeResult] = []
        for etype, accum in entity_avgs.items():
            per_entity.append(EntityTypeResult(
                entity_type=etype,
                precision=accum["precision"] / n,
                recall=accum["recall"] / n,
                f1=accum["f1"] / n,
                support=int(accum["support"] / n),
            ))

        summary_lines = [
            f"Cross-validation aggregated results ({n} folds):",
            f"  Overall P: {avg_p:.4f}",
            f"  Overall R: {avg_r:.4f}",
            f"  Overall F1: {avg_f:.4f}",
            f"  Std F1: {np.std([r.overall_f1 for r in reports]):.4f}",
        ]
        for er in per_entity:
            summary_lines.append(
                f"  {er.entity_type}: P={er.precision:.4f} "
                f"R={er.recall:.4f} F1={er.f1:.4f} (avg support={er.support})"
            )

        return EvaluationReport(
            overall_precision=avg_p,
            overall_recall=avg_r,
            overall_f1=avg_f,
            per_entity=per_entity,
            classification_report_text="\n".join(summary_lines),
        )
