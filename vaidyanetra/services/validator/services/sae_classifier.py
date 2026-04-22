"""
DeBERTa-based Serious Adverse Event (SAE) severity classifier.

Classifies text segments from regulatory submissions into SAE severity
categories using a fine-tuned DeBERTa model:

- **non_serious**: Minor adverse events not meeting seriousness criteria.
- **serious**: Events resulting in hospitalisation, disability, or
  requiring medical intervention.
- **fatal**: Events resulting in death.

Provides per-class probabilities and confidence scores for
explainability and audit trails.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

import torch

from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.validator.schemas import SAEClassification

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# SAE labels
# ---------------------------------------------------------------------------

SAE_LABELS: list[str] = ["non_serious", "serious", "fatal"]

# Keyword patterns for pre-filtering text segments likely to contain AEs
_AE_INDICATOR_RE = re.compile(
    r"\b(?:adverse\s+(?:event|reaction|effect|experience)|"
    r"(?:serious|severe|fatal|life[\s\-]?threatening)\s+"
    r"(?:adverse|event|reaction)|"
    r"hospitaliz(?:ed|ation)|death|died|fatal(?:ity)?|"
    r"disability|congenital\s+anomal|"
    r"medically\s+significant|required\s+intervention|"
    r"sae|susar|ae|adr|"
    r"anaphyla|hepatotoxic|nephrotoxic|cardiotoxic|"
    r"seizure|stroke|hemorrhag|haemorrhag|"
    r"stevens[\s\-]?johnson|toxic\s+epidermal)\b",
    re.IGNORECASE,
)

# Sentence splitting for segment extraction
_SENTENCE_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9\(\[])",
)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


@dataclass
class _SAEModelRegistry:
    """Thread-safe singleton for the DeBERTa SAE classifier."""

    tokenizer: object | None = None
    model: object | None = None
    device: torch.device = torch.device("cpu")
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _loaded: bool = False


_registry = _SAEModelRegistry()


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def load_sae_model(
    model_name: str = "microsoft/deberta-v3-base",
    device: str = "auto",
    num_labels: int = 3,
) -> None:
    """Load the DeBERTa SAE classification model."""
    with _registry._lock:
        if _registry._loaded:
            return
        logger.info("loading_sae_classifier", model=model_name)
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        resolved_device = _resolve_device(device)
        _registry.tokenizer = AutoTokenizer.from_pretrained(model_name)
        _registry.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            ignore_mismatched_sizes=True,
        ).to(resolved_device)
        _registry.model.eval()
        _registry.device = resolved_device
        _registry._loaded = True
        logger.info("sae_classifier_loaded", device=str(resolved_device))


def unload_sae_model() -> None:
    """Release the SAE model from memory."""
    with _registry._lock:
        _registry.tokenizer = None
        _registry.model = None
        _registry._loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def _extract_ae_segments(text: str) -> list[str]:
    """
    Extract text segments likely to describe adverse events.

    Splits text into sentences and returns those matching AE indicator
    patterns. Also includes surrounding context (1 sentence before/after).
    """
    sentences = _SENTENCE_RE.split(text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return [text] if text.strip() else []

    ae_indices: set[int] = set()
    for i, sent in enumerate(sentences):
        if _AE_INDICATOR_RE.search(sent):
            ae_indices.add(i)
            if i > 0:
                ae_indices.add(i - 1)
            if i < len(sentences) - 1:
                ae_indices.add(i + 1)

    if not ae_indices:
        return []

    # Merge consecutive indices into segments
    sorted_indices = sorted(ae_indices)
    segments: list[str] = []
    current_group: list[int] = [sorted_indices[0]]

    for idx in sorted_indices[1:]:
        if idx == current_group[-1] + 1:
            current_group.append(idx)
        else:
            segment = " ".join(sentences[i] for i in current_group)
            segments.append(segment)
            current_group = [idx]

    segment = " ".join(sentences[i] for i in current_group)
    segments.append(segment)

    return segments


def _classify_segment(
    text: str,
    confidence_threshold: float = 0.5,
) -> SAEClassification:
    """Classify a single text segment for SAE severity."""
    tokenizer = _registry.tokenizer
    model = _registry.model

    if tokenizer is None or model is None:
        raise RuntimeError("SAE classifier not loaded.")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    ).to(_registry.device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

    prob_dict = {
        label: round(probs[i].item(), 4)
        for i, label in enumerate(SAE_LABELS)
    }

    predicted_idx = torch.argmax(probs).item()
    predicted_label = SAE_LABELS[predicted_idx]
    confidence = probs[predicted_idx].item()

    # If confidence is below threshold, label as non_serious (conservative)
    if confidence < confidence_threshold:
        predicted_label = "non_serious"
        confidence = prob_dict.get("non_serious", confidence)

    # Truncate flagged text for response
    flagged = text[:300] + "..." if len(text) > 300 else text

    return SAEClassification(
        label=predicted_label,
        confidence=round(confidence, 4),
        probabilities=prob_dict,
        flagged_text=flagged,
    )


def classify_submission(
    text: str,
    *,
    confidence_threshold: float = 0.5,
) -> list[SAEClassification]:
    """
    Classify all adverse-event segments in a regulatory submission.

    Extracts AE-relevant text segments, classifies each with DeBERTa,
    and returns results sorted by severity (fatal > serious > non_serious).

    Args:
        text: Full submission text.
        confidence_threshold: Minimum confidence to accept classification.

    Returns:
        List of SAE classifications for each detected AE segment.
    """
    segments = _extract_ae_segments(text)
    if not segments:
        logger.info("no_ae_segments_detected")
        return []

    results: list[SAEClassification] = []
    for segment in segments:
        classification = _classify_segment(segment, confidence_threshold)
        results.append(classification)

    # Sort by severity: fatal first, then serious, then non_serious
    severity_order = {"fatal": 0, "serious": 1, "non_serious": 2}
    results.sort(key=lambda c: severity_order.get(c.label, 3))

    logger.info(
        "sae_classification_complete",
        num_segments=len(segments),
        num_serious=sum(1 for r in results if r.label in ("serious", "fatal")),
    )

    return results
