"""
NER-based PII/PHI detection engine for VaidyaNetra.

Wraps the ML pipeline's :class:`NERInferenceEngine` to provide
entity detection using a fine-tuned ClinicalBERT (or RoBERTa)
transformer model.  Results are normalised into the same
:class:`DetectedEntity` structure used by the regex engine so
that the hybrid engine can merge outputs from both sources.

The engine is designed for lazy initialisation: the model is loaded
once (via :meth:`load`) and reused across requests.  Thread-safety
is achieved via PyTorch's built-in thread-safe inference mode.

Entity-type mapping
-------------------
The ML label schema uses slightly different names from the service
schema.  This module handles the translation:

    ML Label → Service RedactionType
    ─────────────────────────────────
    PERSON_NAME → NAME
    AADHAAR     → AADHAAR
    PAN         → PAN
    PHONE       → PHONE
    EMAIL       → EMAIL
    ADDRESS     → ADDRESS
    DOB         → DOB
    DIAGNOSIS   → DIAGNOSIS
    MEDICATION  → MEDICATION
    PROCEDURE   → PROCEDURE
    HOSPITAL_ID → HOSPITAL_ID
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ── Entity-type mapping between ML labels and service types ──────────

_ML_TO_SERVICE_TYPE: dict[str, str] = {
    "PERSON_NAME": "NAME",
    "AADHAAR": "AADHAAR",
    "PAN": "PAN",
    "PHONE": "PHONE",
    "EMAIL": "EMAIL",
    "ADDRESS": "ADDRESS",
    "DOB": "DOB",
    "DIAGNOSIS": "DIAGNOSIS",
    "MEDICATION": "MEDICATION",
    "PROCEDURE": "PROCEDURE",
    "HOSPITAL_ID": "HOSPITAL_ID",
}


# ── Shared detection data class ─────────────────────────────────────


@dataclass(frozen=True)
class DetectedEntity:
    """
    A single PII/PHI entity detected in the input text.

    This is the unified representation used by both the regex and
    NER engines.  The hybrid engine merges lists of these objects
    from both sources.

    Attributes:
        entity_type: Canonical entity type name (e.g. ``"AADHAAR"``).
        text: The surface form as it appears in the input.
        start: Character offset of the span start in the original text.
        end: Character offset of the span end (exclusive).
        confidence: Detection confidence score (0.0 -- 1.0).
        source: Detection source identifier: ``"regex"`` or ``"ner"``.
    """

    entity_type: str
    text: str
    start: int
    end: int
    confidence: float = 1.0
    source: str = "ner"


# ── NER Engine ──────────────────────────────────────────────────────


class NERDetectionEngine:
    """
    Transformer-based NER detection engine.

    Wraps the VaidyaNetra ML inference pipeline and translates its
    output into :class:`DetectedEntity` objects.

    The engine runs inference in a thread pool to avoid blocking the
    async event loop, since PyTorch forward passes are CPU/GPU-bound.

    Args:
        checkpoint_path: Path to a trained model checkpoint directory.
        device: PyTorch device string (``"cpu"``, ``"cuda:0"``, etc.).
            Auto-detected when ``None``.
        batch_size: Maximum batch size for inference.
        min_confidence: Minimum softmax confidence to accept a detected
            entity.  Entities below this threshold are discarded.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: Optional[str] = None,
        batch_size: int = 32,
        min_confidence: float = 0.5,
    ) -> None:
        self._checkpoint_path = Path(checkpoint_path)
        self._device = device
        self._batch_size = batch_size
        self._min_confidence = min_confidence
        self._engine: object | None = None  # Lazy-loaded NERInferenceEngine
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` if the model has been loaded."""
        return self._loaded

    def load(self) -> None:
        """
        Load the NER model and tokeniser from the checkpoint.

        This is a synchronous, potentially slow operation that should
        be called once at application startup (inside the lifespan
        hook).

        Raises:
            FileNotFoundError: If the checkpoint directory does not exist.
            ImportError: If ML dependencies (``torch``, ``transformers``)
                are not installed.
        """
        if self._loaded:
            logger.warning("NER engine already loaded; skipping reload.")
            return

        if not self._checkpoint_path.exists():
            raise FileNotFoundError(
                f"NER checkpoint not found: {self._checkpoint_path}"
            )

        try:
            from vaidyanetra.ml.ner_pipeline.inference import NERInferenceEngine
            from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
        except ImportError as exc:
            raise ImportError(
                "ML pipeline dependencies not installed. "
                "Install with: pip install torch transformers datasets seqeval"
            ) from exc

        schema = LabelSchema()
        self._engine = NERInferenceEngine.from_checkpoint(
            self._checkpoint_path,
            schema=schema,
            device=self._device,
            batch_size=self._batch_size,
        )
        self._loaded = True
        logger.info(
            "NER detection engine loaded from %s (device=%s)",
            self._checkpoint_path,
            self._device or "auto",
        )

    async def detect(self, text: str) -> list[DetectedEntity]:
        """
        Detect PII/PHI entities in the given text using NER.

        Runs the transformer model in a thread pool to avoid blocking
        the async event loop.

        Args:
            text: Raw input text to analyse.

        Returns:
            A list of :class:`DetectedEntity` objects.

        Raises:
            RuntimeError: If the engine has not been loaded.
        """
        if not self._loaded or self._engine is None:
            raise RuntimeError(
                "NER engine is not loaded. Call load() first."
            )

        # Run inference in a thread pool (CPU/GPU-bound work)
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            self._engine.predict,
            text,
        )

        entities: list[DetectedEntity] = []
        for span in result.entities:
            # Map ML entity type to service type
            service_type = _ML_TO_SERVICE_TYPE.get(
                span.entity_type, span.entity_type,
            )

            # Apply confidence threshold
            if span.confidence < self._min_confidence:
                continue

            entities.append(DetectedEntity(
                entity_type=service_type,
                text=span.text,
                start=span.start_char,
                end=span.end_char,
                confidence=round(span.confidence, 4),
                source="ner",
            ))

        return entities

    async def detect_batch(
        self,
        texts: list[str],
    ) -> list[list[DetectedEntity]]:
        """
        Detect entities across multiple texts.

        Args:
            texts: List of raw input texts.

        Returns:
            A list of entity lists, one per input text.
        """
        if not self._loaded or self._engine is None:
            raise RuntimeError(
                "NER engine is not loaded. Call load() first."
            )

        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(
            None,
            self._engine.predict_batch,
            texts,
        )

        all_entities: list[list[DetectedEntity]] = []
        for result in results:
            entities: list[DetectedEntity] = []
            for span in result.entities:
                service_type = _ML_TO_SERVICE_TYPE.get(
                    span.entity_type, span.entity_type,
                )
                if span.confidence < self._min_confidence:
                    continue
                entities.append(DetectedEntity(
                    entity_type=service_type,
                    text=span.text,
                    start=span.start_char,
                    end=span.end_char,
                    confidence=round(span.confidence, 4),
                    source="ner",
                ))
            all_entities.append(entities)

        return all_entities
