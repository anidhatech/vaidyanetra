"""
Sentence-embedding-based duplicate detection for regulatory submissions.

Detects near-duplicate entries in adverse event reports, case narratives,
or any repeated records within a submission using cosine similarity of
sentence embeddings from a transformer model.

Model: sentence-transformers/all-MiniLM-L6-v2 (default)
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from itertools import combinations

import torch
import numpy as np

from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.validator.schemas import DuplicateMatch

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


@dataclass
class _EmbeddingRegistry:
    """Thread-safe singleton for the sentence embedding model."""

    tokenizer: object | None = None
    model: object | None = None
    device: torch.device = torch.device("cpu")
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _loaded: bool = False


_registry = _EmbeddingRegistry()


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def load_embedding_model(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "auto",
) -> None:
    """Load the sentence embedding model."""
    with _registry._lock:
        if _registry._loaded:
            return
        logger.info("loading_embedding_model", model=model_name)
        from transformers import AutoTokenizer, AutoModel

        resolved_device = _resolve_device(device)
        _registry.tokenizer = AutoTokenizer.from_pretrained(model_name)
        _registry.model = AutoModel.from_pretrained(model_name).to(resolved_device)
        _registry.model.eval()
        _registry.device = resolved_device
        _registry._loaded = True
        logger.info("embedding_model_loaded", device=str(resolved_device))


def unload_embedding_model() -> None:
    """Release the embedding model from memory."""
    with _registry._lock:
        _registry.tokenizer = None
        _registry.model = None
        _registry._loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Embedding computation
# ---------------------------------------------------------------------------


def _mean_pooling(
    model_output: object,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply mean pooling to transformer outputs using the attention mask."""
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = (
        attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    )
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def _encode_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """
    Encode a list of texts into normalised sentence embeddings.

    Args:
        texts: List of text strings.
        batch_size: Batch size for encoding.

    Returns:
        NumPy array of shape (len(texts), embedding_dim).
    """
    tokenizer = _registry.tokenizer
    model = _registry.model
    if tokenizer is None or model is None:
        raise RuntimeError("Embedding model not loaded.")

    all_embeddings: list[np.ndarray] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(_registry.device)

        with torch.no_grad():
            output = model(**encoded)

        embeddings = _mean_pooling(output, encoded["attention_mask"])

        # L2 normalise
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        all_embeddings.append(embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


# ---------------------------------------------------------------------------
# Sentence extraction
# ---------------------------------------------------------------------------

_SENTENCE_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9\(\[])",
)


def _extract_entries_from_text(text: str) -> list[str]:
    """
    Extract individual entries from text for duplicate detection.

    Tries paragraph splitting first, falls back to sentence splitting.
    Filters out very short entries.
    """
    # Try paragraph-level splitting
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paragraphs) >= 3:
        return [p for p in paragraphs if len(p) >= 20]

    # Fall back to sentence splitting
    sentences = _SENTENCE_RE.split(text.strip())
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) >= 20]


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------


def detect_duplicates(
    text: str,
    *,
    entries: list[str] | None = None,
    similarity_threshold: float = 0.85,
) -> list[DuplicateMatch]:
    """
    Detect near-duplicate entries in a regulatory submission.

    Computes pairwise cosine similarity between entry embeddings and
    flags pairs exceeding the threshold.

    Args:
        text: Full submission text (used to extract entries if not provided).
        entries: Pre-split entries/records. When None, entries are
            extracted automatically from text.
        similarity_threshold: Cosine similarity threshold for duplicates.

    Returns:
        List of DuplicateMatch objects for each detected duplicate pair,
        sorted by similarity score (highest first).
    """
    if entries is None or len(entries) == 0:
        entries = _extract_entries_from_text(text)

    if len(entries) < 2:
        logger.info("too_few_entries_for_duplicate_detection", count=len(entries))
        return []

    logger.info("encoding_entries_for_duplicates", count=len(entries))
    embeddings = _encode_texts(entries)

    # Compute pairwise cosine similarities
    # Since embeddings are L2-normalised, cosine sim = dot product
    similarity_matrix = embeddings @ embeddings.T

    matches: list[DuplicateMatch] = []

    for i, j in combinations(range(len(entries)), 2):
        sim = float(similarity_matrix[i, j])
        if sim >= similarity_threshold:
            matches.append(DuplicateMatch(
                entry_a_index=i,
                entry_b_index=j,
                entry_a_text=entries[i][:200] + ("..." if len(entries[i]) > 200 else ""),
                entry_b_text=entries[j][:200] + ("..." if len(entries[j]) > 200 else ""),
                similarity_score=round(sim, 4),
            ))

    matches.sort(key=lambda m: m.similarity_score, reverse=True)

    logger.info(
        "duplicate_detection_complete",
        num_entries=len(entries),
        num_duplicates=len(matches),
    )

    return matches
