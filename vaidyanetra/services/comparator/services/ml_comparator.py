"""
ML-powered document comparison engine for VaidyaNetra.

Pipeline
--------
1. **Sentence tokenisation** -- split source and target into sentences.
2. **Sentence embedding** -- encode all sentences using Sentence
   Transformers (MPNet or MiniLM) for semantic similarity.
3. **Sentence alignment** -- compute pairwise cosine similarities and
   align sentences using a greedy best-match strategy.
4. **Cross-encoder reranking** -- for aligned pairs in critical sections,
   apply a cross-encoder for high-accuracy similarity scoring.
5. **Token-level diff** -- for modified sentences, compute character-
   and token-level Levenshtein edits.
6. **Change significance scoring** -- score each change on semantic
   impact, structural importance, and regulatory relevance.
7. **Highlighted output** -- produce source/target text with inline
   change markers for visual review.
"""

from __future__ import annotations

import re
import time
import threading
from dataclasses import dataclass, field
from typing import Optional

import torch
import numpy as np

from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.comparator.schemas import (
    ChangeType,
    DeepCompareResponse,
    SectionDiff,
    SentenceAlignment,
    TokenDiff,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Sentence tokenisation (shared with comparator.py's heading detection)
# ---------------------------------------------------------------------------

_SENTENCE_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9\(\[])",
)

_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:\d+\.?\d*\.?\s+)?[A-Z][A-Za-z\s:]{2,}"
    r"|"
    r"[A-Z][A-Z\s]{4,}"
    r")$"
)

# Regulatory keywords that increase significance
_REGULATORY_KEYWORDS = re.compile(
    r"\b(?:shall|must|required|mandatory|prohibited|compliance|"
    r"penalty|fine|deadline|effective\s+date|amendment|"
    r"section\s+\d+|act\s+\d{4}|regulation|notification|"
    r"schedule|annexure|consent|dosage|contraindication)\b",
    re.IGNORECASE,
)


def _tokenise_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    sentences = _SENTENCE_RE.split(text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _detect_section(sentences: list[str], index: int) -> Optional[str]:
    """Walk backwards to find the nearest heading."""
    for i in range(index, -1, -1):
        if _HEADING_RE.match(sentences[i].strip()):
            return sentences[i].strip()
    return None


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


@dataclass
class _ModelRegistry:
    """Thread-safe singleton for embedding and cross-encoder models."""

    embed_tokenizer: object | None = None
    embed_model: object | None = None
    embed_device: torch.device = torch.device("cpu")
    cross_tokenizer: object | None = None
    cross_model: object | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _embed_loaded: bool = False
    _cross_loaded: bool = False


_registry = _ModelRegistry()


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def load_embedding_model(
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
    device: str = "auto",
) -> None:
    """Load the sentence embedding model."""
    with _registry._lock:
        if _registry._embed_loaded:
            return
        logger.info("loading_comparator_embedding_model", model=model_name)
        from transformers import AutoTokenizer, AutoModel

        resolved = _resolve_device(device)
        _registry.embed_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _registry.embed_model = AutoModel.from_pretrained(model_name).to(resolved)
        _registry.embed_model.eval()
        _registry.embed_device = resolved
        _registry._embed_loaded = True
        logger.info("comparator_embedding_model_loaded", device=str(resolved))


def load_cross_encoder(
    model_name: str = "cross-encoder/stsb-distilroberta-base",
) -> None:
    """Load the cross-encoder for high-accuracy similarity."""
    with _registry._lock:
        if _registry._cross_loaded:
            return
        logger.info("loading_cross_encoder", model=model_name)
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        _registry.cross_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _registry.cross_model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
        )
        _registry.cross_model.eval()
        _registry._cross_loaded = True
        logger.info("cross_encoder_loaded")


def unload_all_models() -> None:
    """Release all comparison models."""
    with _registry._lock:
        _registry.embed_tokenizer = None
        _registry.embed_model = None
        _registry.cross_tokenizer = None
        _registry.cross_model = None
        _registry._embed_loaded = False
        _registry._cross_loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    logger.info("comparator_models_unloaded")


# ---------------------------------------------------------------------------
# Embedding computation
# ---------------------------------------------------------------------------


def _mean_pooling(
    model_output: object,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean pooling over token embeddings with attention mask."""
    token_embeddings = model_output.last_hidden_state
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def _encode_sentences(
    sentences: list[str],
    batch_size: int = 32,
) -> np.ndarray:
    """Encode sentences into L2-normalised embeddings."""
    tokenizer = _registry.embed_tokenizer
    model = _registry.embed_model
    if tokenizer is None or model is None:
        raise RuntimeError("Embedding model not loaded.")

    all_embeddings: list[np.ndarray] = []

    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=True,
            max_length=256, return_tensors="pt",
        ).to(_registry.embed_device)

        with torch.no_grad():
            output = model(**encoded)

        embeddings = _mean_pooling(output, encoded["attention_mask"])
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        all_embeddings.append(embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


# ---------------------------------------------------------------------------
# Cross-encoder scoring
# ---------------------------------------------------------------------------


def _cross_encode_pair(sentence_a: str, sentence_b: str) -> float:
    """Score a sentence pair with the cross-encoder (0.0 -- 1.0)."""
    tokenizer = _registry.cross_tokenizer
    model = _registry.cross_model
    if tokenizer is None or model is None:
        raise RuntimeError("Cross-encoder not loaded.")

    inputs = tokenizer(
        sentence_a, sentence_b,
        return_tensors="pt", truncation=True, max_length=512,
        padding=True,
    )
    with torch.no_grad():
        logits = model(**inputs).logits

    # STS cross-encoders output a single regression score
    # Normalise to 0--1 (original scale is roughly 0--5)
    score = logits.squeeze().item()
    return max(0.0, min(1.0, score / 5.0))


# ---------------------------------------------------------------------------
# Token-level Levenshtein diff
# ---------------------------------------------------------------------------


def _levenshtein_token_diff(
    source: str,
    target: str,
) -> list[TokenDiff]:
    """
    Compute token-level Levenshtein diff between two sentences.

    Uses dynamic programming to find the minimum edit sequence at the
    word-token level.
    """
    src_tokens = source.split()
    tgt_tokens = target.split()
    m, n = len(src_tokens), len(tgt_tokens)

    # DP table
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if src_tokens[i - 1] == tgt_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # delete
                    dp[i][j - 1],      # insert
                    dp[i - 1][j - 1],  # replace
                )

    # Backtrace
    diffs: list[TokenDiff] = []
    i, j = m, n
    ops: list[tuple[str, int, str, str | None]] = []

    while i > 0 or j > 0:
        if i > 0 and j > 0 and src_tokens[i - 1] == tgt_tokens[j - 1]:
            ops.append(("equal", j - 1, tgt_tokens[j - 1], None))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("replace", j - 1, tgt_tokens[j - 1], src_tokens[i - 1]))
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ops.append(("insert", j - 1, tgt_tokens[j - 1], None))
            j -= 1
        elif i > 0:
            ops.append(("delete", i - 1, src_tokens[i - 1], None))
            i -= 1

    ops.reverse()

    for op, pos, token, old in ops:
        diffs.append(TokenDiff(
            token=token,
            operation=op,
            position=pos,
            old_token=old,
        ))

    return diffs


# ---------------------------------------------------------------------------
# Sentence alignment (greedy bipartite matching)
# ---------------------------------------------------------------------------


def _align_sentences(
    source_sents: list[str],
    target_sents: list[str],
    source_embeddings: np.ndarray,
    target_embeddings: np.ndarray,
    similarity_threshold: float = 0.75,
) -> list[tuple[int | None, int | None, float]]:
    """
    Align source and target sentences using greedy best-match on
    cosine similarity.

    Returns list of (source_idx, target_idx, similarity) tuples.
    None index means unmatched (addition or deletion).
    """
    if len(source_sents) == 0 and len(target_sents) == 0:
        return []

    if len(source_sents) == 0:
        return [(None, j, 0.0) for j in range(len(target_sents))]

    if len(target_sents) == 0:
        return [(i, None, 0.0) for i in range(len(source_sents))]

    # Compute full similarity matrix
    sim_matrix = source_embeddings @ target_embeddings.T

    used_source: set[int] = set()
    used_target: set[int] = set()
    alignments: list[tuple[int | None, int | None, float]] = []

    # Greedy matching: pick best pairs first
    # Flatten and sort by similarity descending
    pairs = []
    for i in range(len(source_sents)):
        for j in range(len(target_sents)):
            pairs.append((float(sim_matrix[i, j]), i, j))
    pairs.sort(key=lambda x: x[0], reverse=True)

    for sim, i, j in pairs:
        if i in used_source or j in used_target:
            continue
        if sim >= similarity_threshold:
            alignments.append((i, j, sim))
            used_source.add(i)
            used_target.add(j)

    # Unmatched source sentences = deletions
    for i in range(len(source_sents)):
        if i not in used_source:
            # Find best unmatched target
            best_sim = 0.0
            best_j = None
            for j in range(len(target_sents)):
                if j not in used_target and sim_matrix[i, j] > best_sim:
                    best_sim = float(sim_matrix[i, j])
                    best_j = j

            if best_j is not None and best_sim >= similarity_threshold * 0.6:
                alignments.append((i, best_j, best_sim))
                used_source.add(i)
                used_target.add(best_j)
            else:
                alignments.append((i, None, 0.0))
                used_source.add(i)

    # Unmatched target sentences = additions
    for j in range(len(target_sents)):
        if j not in used_target:
            alignments.append((None, j, 0.0))

    # Sort by document order (source index, then target index)
    alignments.sort(key=lambda a: (
        a[0] if a[0] is not None else float("inf"),
        a[1] if a[1] is not None else float("inf"),
    ))

    return alignments


# ---------------------------------------------------------------------------
# Change significance scoring
# ---------------------------------------------------------------------------


def _compute_significance(
    source_text: str | None,
    target_text: str | None,
    change_type: ChangeType,
    semantic_similarity: float,
    section: str | None,
    weights: dict[str, float] | None = None,
) -> float:
    """
    Score how significant a change is on a 0.0 -- 1.0 scale.

    Components:
    - **Semantic** (40%): How much the meaning changed.
    - **Structural** (30%): Is it a heading, section boundary, or key field?
    - **Regulatory** (30%): Does it contain regulatory keywords?
    """
    if weights is None:
        weights = {"semantic": 0.4, "structural": 0.3, "regulatory": 0.3}

    # Semantic component: larger meaning shift = higher significance
    if change_type == ChangeType.UNCHANGED:
        return 0.0

    if change_type in (ChangeType.ADDED, ChangeType.REMOVED):
        semantic_score = 1.0
    else:
        semantic_score = max(0.0, 1.0 - semantic_similarity)

    # Structural component: headings and key fields are more significant
    structural_score = 0.0
    text = source_text or target_text or ""
    if _HEADING_RE.match(text.strip()):
        structural_score = 1.0
    elif any(kw in text.lower() for kw in (
        "patient name", "diagnosis", "dosage", "consent",
        "adverse event", "outcome",
    )):
        structural_score = 0.7
    elif len(text) > 100:
        structural_score = 0.3

    # Regulatory component: presence of regulatory keywords
    regulatory_score = 0.0
    combined = f"{source_text or ''} {target_text or ''}"
    matches = _REGULATORY_KEYWORDS.findall(combined)
    if matches:
        regulatory_score = min(len(matches) * 0.25, 1.0)

    significance = (
        weights.get("semantic", 0.4) * semantic_score
        + weights.get("structural", 0.3) * structural_score
        + weights.get("regulatory", 0.3) * regulatory_score
    )

    return round(min(significance, 1.0), 4)


# ---------------------------------------------------------------------------
# Highlighted text generation
# ---------------------------------------------------------------------------


def _generate_highlights(
    sentences: list[str],
    indices_by_type: dict[int, ChangeType],
) -> str:
    """
    Generate text with inline change markers.

    Markers:
    - ``[+  ...  +]`` for additions
    - ``[-  ...  -]`` for deletions
    - ``[~  ...  ~]`` for modifications
    """
    parts: list[str] = []
    for i, sent in enumerate(sentences):
        change = indices_by_type.get(i)
        if change == ChangeType.ADDED:
            parts.append(f"[+ {sent} +]")
        elif change == ChangeType.REMOVED:
            parts.append(f"[- {sent} -]")
        elif change == ChangeType.MODIFIED:
            parts.append(f"[~ {sent} ~]")
        else:
            parts.append(sent)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


@dataclass
class DeepCompareConfig:
    """Configuration for a single deep comparison run."""

    semantic_threshold: float = 0.75
    cross_encoder_enabled: bool = True
    cross_encoder_threshold: float = 0.80
    compute_token_diffs: bool = True
    context_sentences: int = 2
    significance_weights: dict[str, float] | None = None


def deep_compare(
    source: str,
    target: str,
    *,
    config: DeepCompareConfig | None = None,
    source_document_id: str = "",
    target_document_id: str = "",
) -> DeepCompareResponse:
    """
    ML-powered deep document comparison.

    Steps:
    1. Sentence tokenisation.
    2. Sentence embedding with Sentence Transformers.
    3. Greedy sentence alignment via cosine similarity.
    4. Cross-encoder reranking for critical section pairs.
    5. Token-level Levenshtein diff for modified pairs.
    6. Change significance scoring.
    7. Section-level aggregation.
    8. Highlighted text generation.

    Args:
        source: Baseline document text.
        target: Revised document text.
        config: Comparison configuration.
        source_document_id: Optional source document ID.
        target_document_id: Optional target document ID.

    Returns:
        A :class:`DeepCompareResponse` with alignments, section diffs,
        highlights, and significance scores.
    """
    start_time = time.perf_counter()

    if config is None:
        config = DeepCompareConfig()

    # Step 1: Tokenise
    source_sents = _tokenise_sentences(source)
    target_sents = _tokenise_sentences(target)

    logger.info(
        "deep_compare_start",
        source_sentences=len(source_sents),
        target_sentences=len(target_sents),
    )

    # Step 2: Encode
    all_sents = source_sents + target_sents
    if not all_sents:
        elapsed = (time.perf_counter() - start_time) * 1000
        return DeepCompareResponse(
            summary={"total_changes": 0, "overall_similarity": 1.0},
            processing_time_ms=round(elapsed, 2),
        )

    embeddings = _encode_sentences(all_sents)
    source_emb = embeddings[: len(source_sents)]
    target_emb = embeddings[len(source_sents) :]

    # Step 3: Align
    raw_alignments = _align_sentences(
        source_sents, target_sents,
        source_emb, target_emb,
        similarity_threshold=config.semantic_threshold,
    )

    # Steps 4-6: Build SentenceAlignment objects
    alignments: list[SentenceAlignment] = []
    source_change_map: dict[int, ChangeType] = {}
    target_change_map: dict[int, ChangeType] = {}

    for src_idx, tgt_idx, sim in raw_alignments:
        src_text = source_sents[src_idx] if src_idx is not None else None
        tgt_text = target_sents[tgt_idx] if tgt_idx is not None else None

        # Determine change type
        if src_idx is None:
            change_type = ChangeType.ADDED
        elif tgt_idx is None:
            change_type = ChangeType.REMOVED
        elif sim >= 0.98:
            change_type = ChangeType.UNCHANGED
        else:
            change_type = ChangeType.MODIFIED

        # Section detection
        section = None
        if src_idx is not None:
            section = _detect_section(source_sents, src_idx)
        elif tgt_idx is not None:
            section = _detect_section(target_sents, tgt_idx)

        # Step 4: Cross-encoder for modified pairs in any section
        cross_score: float | None = None
        if (
            change_type == ChangeType.MODIFIED
            and config.cross_encoder_enabled
            and _registry._cross_loaded
            and src_text and tgt_text
        ):
            try:
                cross_score = _cross_encode_pair(src_text, tgt_text)
                # If cross-encoder says very similar, upgrade to unchanged
                if cross_score >= config.cross_encoder_threshold:
                    change_type = ChangeType.UNCHANGED
            except Exception as exc:
                logger.warning("cross_encoder_failed", error=str(exc))

        # Step 5: Token-level diff for MODIFIED
        token_diffs: list[TokenDiff] = []
        if (
            change_type == ChangeType.MODIFIED
            and config.compute_token_diffs
            and src_text and tgt_text
        ):
            token_diffs = _levenshtein_token_diff(src_text, tgt_text)

        # Step 6: Significance scoring
        significance = _compute_significance(
            src_text, tgt_text, change_type, sim,
            section, config.significance_weights,
        )

        # Track changes for highlighting
        if src_idx is not None:
            source_change_map[src_idx] = change_type
        if tgt_idx is not None:
            target_change_map[tgt_idx] = change_type

        alignment = SentenceAlignment(
            source_index=src_idx,
            target_index=tgt_idx,
            source_text=src_text,
            target_text=tgt_text,
            change_type=change_type,
            semantic_similarity=round(sim, 4) if sim > 0 else None,
            cross_encoder_score=round(cross_score, 4) if cross_score is not None else None,
            token_diffs=token_diffs,
            section=section,
            significance_score=significance,
        )
        alignments.append(alignment)

    # Context filtering: keep UNCHANGED only near changes
    change_indices = {
        i for i, a in enumerate(alignments)
        if a.change_type != ChangeType.UNCHANGED
    }
    keep = set()
    for idx in change_indices:
        keep.add(idx)
        for ctx in range(1, config.context_sentences + 1):
            if idx - ctx >= 0:
                keep.add(idx - ctx)
            if idx + ctx < len(alignments):
                keep.add(idx + ctx)
    filtered_alignments = [
        a for i, a in enumerate(alignments) if i in keep
    ]

    # Step 7: Section-level aggregation
    section_stats: dict[str, dict] = {}
    for a in alignments:
        sec = a.section or "Preamble"
        if sec not in section_stats:
            section_stats[sec] = {
                "additions": 0, "deletions": 0, "modifications": 0,
                "significances": [],
            }
        if a.change_type == ChangeType.ADDED:
            section_stats[sec]["additions"] += 1
        elif a.change_type == ChangeType.REMOVED:
            section_stats[sec]["deletions"] += 1
        elif a.change_type == ChangeType.MODIFIED:
            section_stats[sec]["modifications"] += 1
        if a.change_type != ChangeType.UNCHANGED:
            section_stats[sec]["significances"].append(a.significance_score)

    section_diffs: list[SectionDiff] = []
    for sec_name, stats in section_stats.items():
        total = stats["additions"] + stats["deletions"] + stats["modifications"]
        if total == 0:
            continue
        sigs = stats["significances"]
        avg_sig = sum(sigs) / len(sigs) if sigs else 0.0
        section_diffs.append(SectionDiff(
            section_name=sec_name,
            change_count=total,
            additions=stats["additions"],
            deletions=stats["deletions"],
            modifications=stats["modifications"],
            avg_significance=round(avg_sig, 4),
            is_critical=avg_sig >= 0.6,
        ))

    section_diffs.sort(key=lambda s: s.avg_significance, reverse=True)

    # Step 8: Highlighted text
    highlighted_source = _generate_highlights(source_sents, source_change_map)
    highlighted_target = _generate_highlights(target_sents, target_change_map)

    # Aggregate summary
    additions = sum(1 for a in alignments if a.change_type == ChangeType.ADDED)
    deletions = sum(1 for a in alignments if a.change_type == ChangeType.REMOVED)
    modifications = sum(1 for a in alignments if a.change_type == ChangeType.MODIFIED)
    total_changes = additions + deletions + modifications

    change_sigs = [
        a.significance_score for a in alignments
        if a.change_type != ChangeType.UNCHANGED
    ]
    avg_significance = sum(change_sigs) / len(change_sigs) if change_sigs else 0.0

    # Overall similarity from embedding cosine (document-level)
    if len(source_emb) > 0 and len(target_emb) > 0:
        source_doc_emb = source_emb.mean(axis=0)
        target_doc_emb = target_emb.mean(axis=0)
        norm_s = np.linalg.norm(source_doc_emb)
        norm_t = np.linalg.norm(target_doc_emb)
        if norm_s > 0 and norm_t > 0:
            overall_sim = float(
                np.dot(source_doc_emb, target_doc_emb)
                / (norm_s * norm_t)
            )
        else:
            overall_sim = 0.0
    else:
        overall_sim = 0.0

    critical_changes = sum(
        1 for a in alignments
        if a.significance_score >= 0.6 and a.change_type != ChangeType.UNCHANGED
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return DeepCompareResponse(
        alignments=filtered_alignments,
        section_diffs=section_diffs,
        summary={
            "source_document_id": source_document_id,
            "target_document_id": target_document_id,
            "total_changes": total_changes,
            "additions": additions,
            "deletions": deletions,
            "modifications": modifications,
            "overall_similarity": round(overall_sim, 4),
            "avg_significance": round(avg_significance, 4),
            "critical_changes": critical_changes,
            "source_sentences": len(source_sents),
            "target_sentences": len(target_sents),
        },
        highlighted_source=highlighted_source,
        highlighted_target=highlighted_target,
        processing_time_ms=round(elapsed_ms, 2),
    )
