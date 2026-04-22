"""
Model management for the VaidyaNetra NER pipeline.

Handles loading pre-trained transformer models and tokenisers from
HuggingFace Hub or local checkpoints, configuring them for token
classification, and saving/restoring trained models.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

logger = logging.getLogger(__name__)


class NERModelManager:
    """
    Manages the lifecycle of a token-classification transformer model.

    Responsibilities:

    * Load a pre-trained model and tokeniser from HuggingFace Hub or
      a local directory.
    * Configure the classification head with the correct number of
      labels and label-to-ID mappings.
    * Save a trained model and tokeniser to disk.
    * Load a previously saved checkpoint for continued training or
      inference.

    Args:
        model_name: HuggingFace model identifier or local path.
        schema: BIO label schema defining the number and names of
            labels.
        cache_dir: Optional directory for caching downloaded models.

    Example::

        schema = LabelSchema()
        manager = NERModelManager("emilyalsentzer/Bio_ClinicalBERT", schema)
        model, tokenizer = manager.load()
        # ... training ...
        manager.save(model, tokenizer, "outputs/best-model")
    """

    def __init__(
        self,
        model_name: str,
        schema: LabelSchema,
        cache_dir: Optional[str] = None,
    ) -> None:
        self._model_name = model_name
        self._schema = schema
        self._cache_dir = cache_dir

    def load(self) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        """
        Load the pre-trained model and tokeniser.

        The model's classification head is initialised with random
        weights sized to match the label schema.  The ``id2label``
        and ``label2id`` mappings are written into the model config
        so they are persisted on save.

        Returns:
            A 2-tuple of ``(model, tokenizer)``.
        """
        logger.info(
            "Loading model '%s' with %d labels",
            self._model_name, self._schema.num_labels,
        )

        config = AutoConfig.from_pretrained(
            self._model_name,
            num_labels=self._schema.num_labels,
            id2label=self._schema.id_to_label,
            label2id=self._schema.label_to_id,
            finetuning_task="ner",
            cache_dir=self._cache_dir,
        )

        model = AutoModelForTokenClassification.from_pretrained(
            self._model_name,
            config=config,
            cache_dir=self._cache_dir,
            ignore_mismatched_sizes=True,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            self._model_name,
            cache_dir=self._cache_dir,
            use_fast=True,
            add_prefix_space=self._needs_prefix_space(),
        )

        logger.info(
            "Model loaded: %s (%.1fM parameters)",
            model.__class__.__name__,
            sum(p.numel() for p in model.parameters()) / 1e6,
        )

        return model, tokenizer

    def load_from_checkpoint(
        self,
        checkpoint_path: str | Path,
    ) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        """
        Load a model and tokeniser from a saved checkpoint directory.

        The checkpoint must contain the model weights, config, and
        tokeniser files as produced by :meth:`save`.

        Args:
            checkpoint_path: Path to the checkpoint directory.

        Returns:
            A 2-tuple of ``(model, tokenizer)``.

        Raises:
            FileNotFoundError: If the checkpoint directory does not exist.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint directory not found: {checkpoint_path}"
            )

        logger.info("Loading checkpoint from %s", checkpoint_path)

        model = AutoModelForTokenClassification.from_pretrained(
            str(checkpoint_path),
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(checkpoint_path),
            use_fast=True,
        )

        return model, tokenizer

    def save(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        output_path: str | Path,
    ) -> Path:
        """
        Save the model and tokeniser to a directory.

        Saves model weights, config (including label mappings), and
        tokeniser files.  Also writes the label schema as a standalone
        JSON file for downstream consumers.

        Args:
            model: The trained model.
            tokenizer: The tokeniser.
            output_path: Destination directory.

        Returns:
            The resolved output path.
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(str(output_path))
        tokenizer.save_pretrained(str(output_path))

        # Save label schema as a standalone JSON for inference pipelines
        import json

        schema_path = output_path / "label_schema.json"
        with open(schema_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "entity_types": list(self._schema.entity_types),
                    "label_list": self._schema.label_list,
                    "label_to_id": self._schema.label_to_id,
                    "id_to_label": {
                        str(k): v
                        for k, v in self._schema.id_to_label.items()
                    },
                    "num_labels": self._schema.num_labels,
                },
                fh,
                indent=2,
            )

        logger.info(
            "Model, tokenizer, and label schema saved to %s",
            output_path,
        )
        return output_path

    def _needs_prefix_space(self) -> bool:
        """
        Determine whether the tokeniser requires a leading space.

        RoBERTa-family models need ``add_prefix_space=True`` because
        their BPE tokeniser is sensitive to whitespace.  BERT-family
        models do not.

        Returns:
            ``True`` for RoBERTa-family models, ``False`` otherwise.
        """
        name_lower = self._model_name.lower()
        roberta_indicators = ("roberta", "xlm-r", "deberta")
        return any(indicator in name_lower for indicator in roberta_indicators)
