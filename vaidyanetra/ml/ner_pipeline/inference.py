"""
Inference engine for the VaidyaNetra NER pipeline.

Provides a high-level API for running trained NER models on raw text,
returning structured entity spans with confidence scores.  Handles
tokenisation, sub-word aggregation, and span reconstruction.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

logger = logging.getLogger(__name__)


@dataclass
class EntitySpan:
    """
    A single detected entity span in the input text.

    Attributes:
        entity_type: Canonical entity type (e.g. ``"AADHAAR"``).
        text: The surface form as it appears in the input.
        start_char: Character offset of the span start in the
            original text.
        end_char: Character offset of the span end (exclusive).
        start_token: Index of the first token in the span.
        end_token: Index of the last token in the span (inclusive).
        confidence: Mean softmax probability across the span tokens.
        label_sequence: The BIO labels assigned to each token in
            the span.
    """

    entity_type: str
    text: str
    start_char: int
    end_char: int
    start_token: int = 0
    end_token: int = 0
    confidence: float = 0.0
    label_sequence: list[str] = field(default_factory=list)


@dataclass
class InferenceResult:
    """
    Complete inference output for a single input text.

    Attributes:
        text: The original input text.
        entities: List of detected entity spans.
        tokens: The token strings produced by the tokeniser.
        labels: The predicted BIO label for each token.
        probabilities: The softmax probability for the predicted
            label at each token position.
    """

    text: str
    entities: list[EntitySpan] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    probabilities: list[float] = field(default_factory=list)


class NERInferenceEngine:
    """
    Run a trained VaidyaNetra NER model on raw text.

    The engine handles:

    1. Tokenisation with the model's own tokeniser.
    2. Batched inference with softmax probability extraction.
    3. Sub-word label aggregation (first-sub-word strategy).
    4. BIO span reconstruction into :class:`EntitySpan` objects.
    5. Character-offset mapping back to the original text.

    Args:
        model: A trained ``AutoModelForTokenClassification``.
        tokenizer: The corresponding tokeniser.
        schema: The BIO label schema.
        device: PyTorch device string (e.g. ``"cpu"``, ``"cuda:0"``).
            Auto-detected when ``None``.
        batch_size: Maximum number of sequences per forward pass.

    Example::

        engine = NERInferenceEngine.from_checkpoint("outputs/best-model")
        result = engine.predict("Patient Rajesh Kumar, Aadhaar 2345 6789 0123")
        for entity in result.entities:
            print(f"{entity.entity_type}: {entity.text} ({entity.confidence:.2f})")
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        schema: LabelSchema,
        device: Optional[str] = None,
        batch_size: int = 32,
    ) -> None:
        self._schema = schema
        self._tokenizer = tokenizer
        self._batch_size = batch_size

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)

        self._model = model.to(self._device)
        self._model.eval()

        logger.info(
            "NER inference engine ready on %s (%s)",
            self._device, model.__class__.__name__,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        schema: LabelSchema | None = None,
        device: Optional[str] = None,
        batch_size: int = 32,
    ) -> NERInferenceEngine:
        """
        Load an inference engine from a saved checkpoint.

        Args:
            checkpoint_path: Path to the model directory.
            schema: Label schema.  If ``None``, the default schema
                is used.
            device: PyTorch device string.
            batch_size: Batch size for inference.

        Returns:
            A ready-to-use :class:`NERInferenceEngine`.
        """
        checkpoint_path = Path(checkpoint_path)
        model = AutoModelForTokenClassification.from_pretrained(
            str(checkpoint_path),
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(checkpoint_path),
            use_fast=True,
        )
        schema = schema or LabelSchema()
        return cls(model, tokenizer, schema, device, batch_size)

    def predict(self, text: str) -> InferenceResult:
        """
        Run NER on a single text string.

        Args:
            text: Raw input text.

        Returns:
            An :class:`InferenceResult` with detected entities.
        """
        if not text.strip():
            return InferenceResult(text=text)

        results = self.predict_batch([text])
        return results[0]

    def predict_batch(self, texts: list[str]) -> list[InferenceResult]:
        """
        Run NER on a batch of text strings.

        Long texts are automatically truncated to the model's maximum
        sequence length.

        Args:
            texts: List of raw input texts.

        Returns:
            A list of :class:`InferenceResult` objects, one per input.
        """
        all_results: list[InferenceResult] = []

        for batch_start in range(0, len(texts), self._batch_size):
            batch_texts = texts[batch_start : batch_start + self._batch_size]
            batch_results = self._predict_chunk(batch_texts)
            all_results.extend(batch_results)

        return all_results

    def _predict_chunk(self, texts: list[str]) -> list[InferenceResult]:
        """Run inference on a single batch chunk."""
        encodings = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
            return_offsets_mapping=True,
        )

        offset_mapping = encodings.pop("offset_mapping")
        input_ids = encodings["input_ids"].to(self._device)
        attention_mask = encodings["attention_mask"].to(self._device)

        with torch.no_grad():
            outputs = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            pred_ids = torch.argmax(probs, dim=-1)
            max_probs = torch.max(probs, dim=-1).values

        pred_ids_np = pred_ids.cpu().numpy()
        max_probs_np = max_probs.cpu().numpy()
        attention_np = attention_mask.cpu().numpy()
        offset_np = offset_mapping.numpy()
        input_ids_np = input_ids.cpu().numpy()

        results: list[InferenceResult] = []

        for seq_idx in range(len(texts)):
            text = texts[seq_idx]
            seq_preds = pred_ids_np[seq_idx]
            seq_probs = max_probs_np[seq_idx]
            seq_mask = attention_np[seq_idx]
            seq_offsets = offset_np[seq_idx]
            seq_input_ids = input_ids_np[seq_idx]

            tokens: list[str] = []
            labels: list[str] = []
            probabilities: list[float] = []
            active_offsets: list[tuple[int, int]] = []

            for pos_idx in range(len(seq_mask)):
                if seq_mask[pos_idx] == 0:
                    break

                token_str = self._tokenizer.decode(
                    [int(seq_input_ids[pos_idx])],
                    skip_special_tokens=False,
                )

                # Skip special tokens
                if int(seq_input_ids[pos_idx]) in self._tokenizer.all_special_ids:
                    continue

                label = self._schema.id_to_label.get(int(seq_preds[pos_idx]), "O")
                prob = float(seq_probs[pos_idx])

                tokens.append(token_str)
                labels.append(label)
                probabilities.append(prob)
                active_offsets.append(
                    (int(seq_offsets[pos_idx][0]), int(seq_offsets[pos_idx][1]))
                )

            entities = self._extract_entities(
                text, tokens, labels, probabilities, active_offsets,
            )

            results.append(InferenceResult(
                text=text,
                entities=entities,
                tokens=tokens,
                labels=labels,
                probabilities=probabilities,
            ))

        return results

    def _extract_entities(
        self,
        text: str,
        tokens: list[str],
        labels: list[str],
        probabilities: list[float],
        offsets: list[tuple[int, int]],
    ) -> list[EntitySpan]:
        """
        Reconstruct entity spans from token-level BIO predictions.

        Uses the standard BIO decoding algorithm: a ``B-`` tag starts
        a new entity, consecutive ``I-`` tags of the same type extend
        it, and any other transition closes the current entity.

        Args:
            text: Original input text.
            tokens: Token strings.
            labels: Predicted BIO labels.
            probabilities: Per-token confidence scores.
            offsets: Character offset pairs for each token.

        Returns:
            A list of :class:`EntitySpan` objects.
        """
        entities: list[EntitySpan] = []
        current_entity: dict | None = None

        for idx, (label, prob) in enumerate(zip(labels, probabilities)):
            if self._schema.is_begin(label):
                # Close any open entity
                if current_entity is not None:
                    entities.append(self._finalise_entity(text, current_entity))

                etype = self._schema.get_entity_type(label)
                current_entity = {
                    "entity_type": etype,
                    "start_token": idx,
                    "end_token": idx,
                    "start_char": offsets[idx][0],
                    "end_char": offsets[idx][1],
                    "probs": [prob],
                    "labels": [label],
                }

            elif self._schema.is_inside(label) and current_entity is not None:
                etype = self._schema.get_entity_type(label)
                if etype == current_entity["entity_type"]:
                    current_entity["end_token"] = idx
                    current_entity["end_char"] = offsets[idx][1]
                    current_entity["probs"].append(prob)
                    current_entity["labels"].append(label)
                else:
                    entities.append(self._finalise_entity(text, current_entity))
                    current_entity = None
            else:
                if current_entity is not None:
                    entities.append(self._finalise_entity(text, current_entity))
                    current_entity = None

        # Close final entity
        if current_entity is not None:
            entities.append(self._finalise_entity(text, current_entity))

        return entities

    @staticmethod
    def _finalise_entity(text: str, entity_data: dict) -> EntitySpan:
        """Build an EntitySpan from accumulated token data."""
        start_c = entity_data["start_char"]
        end_c = entity_data["end_char"]
        span_text = text[start_c:end_c]
        mean_conf = float(np.mean(entity_data["probs"]))

        return EntitySpan(
            entity_type=entity_data["entity_type"],
            text=span_text,
            start_char=start_c,
            end_char=end_c,
            start_token=entity_data["start_token"],
            end_token=entity_data["end_token"],
            confidence=round(mean_conf, 4),
            label_sequence=entity_data["labels"],
        )
