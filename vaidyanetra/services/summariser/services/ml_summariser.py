"""
ML-based summarisation engine for long regulatory documents.

Pipeline
--------
1. **Chunking** -- split documents into overlapping chunks that fit within
   BigBird-PEGASUS's 4096-token context window, preserving section
   boundaries where possible.
2. **Abstractive summarisation** -- generate per-chunk summaries using
   BigBird-PEGASUS (google/bigbird-pegasus-large-pubmed).
3. **Optional refinement** -- pass the concatenated chunk summaries through
   LLaMA 3 for coherence, de-duplication, and insight extraction.
4. **Factual consistency** -- score the final summary against source chunks
   using an NLI cross-encoder (DeBERTa-v3).

Designed for 10K+ token regulatory documents with section-wise output.
"""

from __future__ import annotations

import re
import time
import threading
from dataclasses import dataclass, field
from typing import Optional

import torch

from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.summariser.schemas import (
    ConsistencyScore,
    SectionSummary,
    SummariseResponse,
)
from vaidyanetra.services.summariser.services.summariser import (
    extract_dates_and_deadlines,
    extract_key_findings,
    extract_recommendations,
    extract_regulatory_references,
    tokenise_sentences,
    tokenise_words,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Model registry (singleton, thread-safe lazy loading)
# ---------------------------------------------------------------------------

@dataclass
class _ModelRegistry:
    """Holds loaded model references. Loaded lazily on first use."""

    bigbird_tokenizer: object | None = None
    bigbird_model: object | None = None
    llama_tokenizer: object | None = None
    llama_model: object | None = None
    nli_tokenizer: object | None = None
    nli_model: object | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _bigbird_loaded: bool = False
    _llama_loaded: bool = False
    _nli_loaded: bool = False


_registry = _ModelRegistry()


def _resolve_device(device_str: str) -> torch.device:
    """Resolve 'auto' to the best available device."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def load_bigbird_model(
    model_name: str = "google/bigbird-pegasus-large-pubmed",
    device: str = "auto",
) -> None:
    """Load BigBird-PEGASUS model and tokenizer into the registry."""
    with _registry._lock:
        if _registry._bigbird_loaded:
            return
        logger.info("loading_bigbird_model", model=model_name)
        from transformers import AutoTokenizer, BigBirdPegasusForConditionalGeneration

        resolved_device = _resolve_device(device)
        _registry.bigbird_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _registry.bigbird_model = BigBirdPegasusForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if resolved_device.type == "cuda" else torch.float32,
        ).to(resolved_device)
        _registry.bigbird_model.eval()
        _registry._bigbird_loaded = True
        logger.info("bigbird_model_loaded", device=str(resolved_device))


def load_llama_model(
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    device: str = "auto",
) -> None:
    """Load LLaMA 3 model and tokenizer into the registry."""
    with _registry._lock:
        if _registry._llama_loaded:
            return
        logger.info("loading_llama_model", model=model_name)
        from transformers import AutoTokenizer, AutoModelForCausalLM

        resolved_device = _resolve_device(device)
        _registry.llama_tokenizer = AutoTokenizer.from_pretrained(
            model_name, padding_side="left",
        )
        if _registry.llama_tokenizer.pad_token is None:
            _registry.llama_tokenizer.pad_token = _registry.llama_tokenizer.eos_token
        _registry.llama_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if resolved_device.type in ("cuda", "mps") else torch.float32,
            device_map="auto" if resolved_device.type == "cuda" else None,
        )
        if resolved_device.type != "cuda":
            _registry.llama_model = _registry.llama_model.to(resolved_device)
        _registry.llama_model.eval()
        _registry._llama_loaded = True
        logger.info("llama_model_loaded", device=str(resolved_device))


def load_nli_model(
    model_name: str = "cross-encoder/nli-deberta-v3-base",
) -> None:
    """Load the NLI cross-encoder for factual consistency scoring."""
    with _registry._lock:
        if _registry._nli_loaded:
            return
        logger.info("loading_nli_model", model=model_name)
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        _registry.nli_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _registry.nli_model = AutoModelForSequenceClassification.from_pretrained(model_name)
        _registry.nli_model.eval()
        _registry._nli_loaded = True
        logger.info("nli_model_loaded")


def unload_all_models() -> None:
    """Release all loaded models from memory."""
    with _registry._lock:
        _registry.bigbird_tokenizer = None
        _registry.bigbird_model = None
        _registry.llama_tokenizer = None
        _registry.llama_model = None
        _registry.nli_tokenizer = None
        _registry.nli_model = None
        _registry._bigbird_loaded = False
        _registry._llama_loaded = False
        _registry._nli_loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    logger.info("all_models_unloaded")


# ---------------------------------------------------------------------------
# Document chunking
# ---------------------------------------------------------------------------

# Regex to detect section headings in regulatory documents
_SECTION_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:CHAPTER|PART|SECTION|ARTICLE|SCHEDULE|ANNEXURE|APPENDIX)"
    r"[\s\-]*[IVXLCDM0-9]+"
    r"|"
    r"\d+\.\s+[A-Z][A-Za-z\s]+"
    r"|"
    r"[A-Z][A-Z\s]{4,}$"
    r")",
    re.MULTILINE,
)


@dataclass
class DocumentChunk:
    """A chunk of the source document ready for summarisation."""

    chunk_id: int
    text: str
    char_start: int
    char_end: int
    detected_heading: str = ""


def chunk_document(
    text: str,
    max_chunk_tokens: int = 4096,
    overlap_tokens: int = 256,
    tokenizer: object | None = None,
) -> list[DocumentChunk]:
    """
    Split a long document into overlapping chunks that respect section
    boundaries where possible.

    Strategy:
    1. Try to split on section headings first.
    2. If a section exceeds ``max_chunk_tokens``, split it on paragraph
       boundaries with token overlap.
    3. Final fallback: split on sentence boundaries.
    """
    if tokenizer is None:
        tokenizer = _registry.bigbird_tokenizer
    if tokenizer is None:
        raise RuntimeError(
            "BigBird tokenizer not loaded. Call load_bigbird_model() first."
        )

    # Find section boundaries
    headings = list(_SECTION_HEADING_RE.finditer(text))
    sections: list[tuple[str, str, int, int]] = []  # (heading, body, start, end)

    if headings:
        for i, match in enumerate(headings):
            heading = match.group().strip()
            start = match.start()
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            body = text[start:end]
            sections.append((heading, body, start, end))
    else:
        sections.append(("", text, 0, len(text)))

    chunks: list[DocumentChunk] = []
    chunk_id = 0

    for heading, section_text, sec_start, sec_end in sections:
        token_ids = tokenizer.encode(section_text, add_special_tokens=False)

        if len(token_ids) <= max_chunk_tokens:
            chunks.append(DocumentChunk(
                chunk_id=chunk_id,
                text=section_text,
                char_start=sec_start,
                char_end=sec_end,
                detected_heading=heading,
            ))
            chunk_id += 1
        else:
            # Split oversized section into overlapping chunks
            paragraphs = section_text.split("\n\n")
            current_text = ""
            current_start = sec_start

            for para in paragraphs:
                candidate = current_text + "\n\n" + para if current_text else para
                candidate_tokens = tokenizer.encode(candidate, add_special_tokens=False)

                if len(candidate_tokens) > max_chunk_tokens and current_text:
                    char_end = current_start + len(current_text)
                    chunks.append(DocumentChunk(
                        chunk_id=chunk_id,
                        text=current_text,
                        char_start=current_start,
                        char_end=char_end,
                        detected_heading=heading if chunk_id == 0 or not chunks else "",
                    ))
                    chunk_id += 1

                    # Compute overlap: take trailing text worth overlap_tokens
                    if overlap_tokens > 0:
                        overlap_text = _get_overlap_text(
                            current_text, overlap_tokens, tokenizer,
                        )
                        current_text = overlap_text + "\n\n" + para
                        current_start = char_end - len(overlap_text)
                    else:
                        current_text = para
                        current_start = char_end
                else:
                    current_text = candidate

            # Flush remaining text
            if current_text.strip():
                chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    text=current_text,
                    char_start=current_start,
                    char_end=sec_end,
                    detected_heading="",
                ))
                chunk_id += 1

    # Edge case: empty document
    if not chunks:
        chunks.append(DocumentChunk(
            chunk_id=0,
            text=text,
            char_start=0,
            char_end=len(text),
        ))

    return chunks


def _get_overlap_text(
    text: str, overlap_tokens: int, tokenizer: object,
) -> str:
    """Extract the trailing portion of text worth ``overlap_tokens``."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= overlap_tokens:
        return text
    overlap_ids = tokens[-overlap_tokens:]
    return tokenizer.decode(overlap_ids, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# BigBird-PEGASUS summarisation
# ---------------------------------------------------------------------------


def _summarise_chunk_bigbird(
    chunk_text: str,
    max_output_tokens: int = 512,
    num_beams: int = 4,
    length_penalty: float = 1.0,
) -> str:
    """Generate an abstractive summary for a single chunk using BigBird-PEGASUS."""
    tokenizer = _registry.bigbird_tokenizer
    model = _registry.bigbird_model
    if tokenizer is None or model is None:
        raise RuntimeError("BigBird-PEGASUS not loaded.")

    device = next(model.parameters()).device
    inputs = tokenizer(
        chunk_text,
        return_tensors="pt",
        max_length=4096,
        truncation=True,
        padding="longest",
    ).to(device)

    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            max_length=max_output_tokens,
            num_beams=num_beams,
            length_penalty=length_penalty,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )

    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary.strip()


# ---------------------------------------------------------------------------
# LLaMA 3 refinement
# ---------------------------------------------------------------------------

_LLAMA_REFINE_PROMPT = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a regulatory document analyst. Given chunk-level summaries of a long document, produce:
1. A single coherent, concise summary that eliminates redundancy and preserves all key facts.
2. A list of 3-7 key insights (bullet points) capturing the most important takeaways.

Be precise, factual, and use formal language appropriate for regulatory documents.
Do not hallucinate or add information not present in the input summaries.

Format your response as:
SUMMARY:
<your summary>

KEY INSIGHTS:
- <insight 1>
- <insight 2>
...<|eot_id|><|start_header_id|>user<|end_header_id|>
Here are the chunk-level summaries from a regulatory document:

{chunk_summaries}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""


def _refine_with_llama(
    chunk_summaries: list[str],
    max_new_tokens: int = 1024,
    temperature: float = 0.2,
) -> tuple[str, list[str]]:
    """
    Refine chunk summaries into a coherent final summary using LLaMA 3.

    Returns:
        Tuple of (refined_summary, key_insights).
    """
    tokenizer = _registry.llama_tokenizer
    model = _registry.llama_model
    if tokenizer is None or model is None:
        raise RuntimeError("LLaMA 3 not loaded.")

    numbered_summaries = "\n\n".join(
        f"[Chunk {i + 1}]: {s}" for i, s in enumerate(chunk_summaries)
    )
    prompt = _LLAMA_REFINE_PROMPT.format(chunk_summaries=numbered_summaries)

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8192)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            top_p=0.9 if temperature > 0 else None,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only the generated portion
    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True).strip()

    return _parse_llama_response(response)


def _parse_llama_response(response: str) -> tuple[str, list[str]]:
    """Parse the structured LLaMA response into summary and key insights."""
    summary = response
    insights: list[str] = []

    summary_match = re.search(
        r"SUMMARY:\s*\n(.*?)(?=KEY INSIGHTS:|$)", response, re.DOTALL,
    )
    if summary_match:
        summary = summary_match.group(1).strip()

    insights_match = re.search(r"KEY INSIGHTS:\s*\n(.*)", response, re.DOTALL)
    if insights_match:
        raw_insights = insights_match.group(1).strip()
        for line in raw_insights.split("\n"):
            line = line.strip()
            if line.startswith("- "):
                insights.append(line[2:].strip())
            elif line.startswith("* "):
                insights.append(line[2:].strip())
            elif line and not line.startswith("SUMMARY"):
                insights.append(line)

    return summary, insights


# ---------------------------------------------------------------------------
# Factual consistency scoring (NLI-based)
# ---------------------------------------------------------------------------


def compute_consistency(
    source_text: str,
    summary_text: str,
) -> ConsistencyScore:
    """
    Score factual consistency between source and summary using NLI.

    Splits the summary into individual claims (sentences), and for each
    claim checks entailment against relevant source passages.

    Label mapping for cross-encoder/nli-deberta-v3-base:
        0 = contradiction, 1 = entailment, 2 = neutral
    """
    tokenizer = _registry.nli_tokenizer
    model = _registry.nli_model
    if tokenizer is None or model is None:
        raise RuntimeError("NLI model not loaded.")

    claims = tokenise_sentences(summary_text)
    if not claims:
        return ConsistencyScore(overall_score=0.0, num_claims_checked=0)

    # Use source sentences as evidence passages
    source_sentences = tokenise_sentences(source_text)
    if not source_sentences:
        return ConsistencyScore(overall_score=0.0, num_claims_checked=0)

    # For efficiency, limit source passages to most relevant ones per claim
    # using simple word overlap as a pre-filter
    entailment_count = 0
    contradiction_count = 0
    neutral_count = 0
    total_checked = 0

    for claim in claims:
        # Find top-5 most relevant source sentences by word overlap
        claim_words = set(tokenise_words(claim))
        scored_sources = []
        for src in source_sentences:
            src_words = set(tokenise_words(src))
            overlap = len(claim_words & src_words)
            scored_sources.append((overlap, src))
        scored_sources.sort(key=lambda x: x[0], reverse=True)
        top_sources = [s for _, s in scored_sources[:5]]

        # Check each claim against its most relevant sources
        best_label = 2  # default neutral
        best_entailment_score = 0.0

        for source_passage in top_sources:
            pair_text = source_passage + " [SEP] " + claim
            inputs = tokenizer(
                pair_text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            with torch.no_grad():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]

            # Label 1 = entailment for this model
            if probs[1].item() > best_entailment_score:
                best_entailment_score = probs[1].item()
                best_label = torch.argmax(probs).item()

        if best_label == 1:
            entailment_count += 1
        elif best_label == 0:
            contradiction_count += 1
        else:
            neutral_count += 1
        total_checked += 1

    entailment_ratio = entailment_count / total_checked if total_checked else 0.0
    contradiction_ratio = contradiction_count / total_checked if total_checked else 0.0
    neutral_ratio = neutral_count / total_checked if total_checked else 0.0

    # Overall score: high entailment, low contradiction
    overall_score = max(0.0, entailment_ratio - contradiction_ratio)

    return ConsistencyScore(
        overall_score=round(overall_score, 4),
        entailment_ratio=round(entailment_ratio, 4),
        contradiction_ratio=round(contradiction_ratio, 4),
        neutral_ratio=round(neutral_ratio, 4),
        num_claims_checked=total_checked,
    )


# ---------------------------------------------------------------------------
# Key insight extraction (non-LLaMA fallback)
# ---------------------------------------------------------------------------


def _extract_key_insights_from_summary(
    summary_text: str,
    source_text: str,
) -> list[str]:
    """
    Extract key insights by combining extractive findings with summary
    sentence ranking. Used when LLaMA refinement is not available.
    """
    summary_sentences = tokenise_sentences(summary_text)
    source_sentences = tokenise_sentences(source_text)

    insights: list[str] = []

    # Pull key findings from source
    findings = extract_key_findings(source_sentences)
    for f in findings[:3]:
        if len(f) <= 200:
            insights.append(f)

    # Pull recommendations from source
    recs = extract_recommendations(source_sentences)
    for r in recs[:2]:
        if len(r) <= 200:
            insights.append(r)

    # If we still need more, add concise summary sentences
    if len(insights) < 3:
        for sent in summary_sentences:
            if sent not in insights and len(sent) <= 200:
                insights.append(sent)
                if len(insights) >= 5:
                    break

    return insights[:7]


# ---------------------------------------------------------------------------
# Main pipeline orchestrator
# ---------------------------------------------------------------------------


@dataclass
class MLSummarisationConfig:
    """Configuration for a single ML summarisation run."""

    max_chunk_tokens: int = 4096
    chunk_overlap_tokens: int = 256
    max_output_tokens: int = 512
    num_beams: int = 4
    length_penalty: float = 1.0
    include_section_summaries: bool = True
    refine_with_llama: bool = False
    llama_max_new_tokens: int = 1024
    llama_temperature: float = 0.2
    check_consistency: bool = True
    extract_metadata: bool = True


def summarise_document(
    text: str,
    *,
    config: MLSummarisationConfig | None = None,
) -> SummariseResponse:
    """
    End-to-end ML summarisation pipeline for long regulatory documents.

    Steps:
    1. Chunk the document respecting section boundaries.
    2. Generate per-chunk summaries via BigBird-PEGASUS.
    3. Optionally refine with LLaMA 3.
    4. Extract key insights.
    5. Score factual consistency.

    Args:
        text: Source document text (supports 10K+ tokens).
        config: Pipeline configuration.

    Returns:
        A :class:`SummariseResponse` with summary, insights, confidence,
        section summaries, consistency score, and metadata.
    """
    start_time = time.perf_counter()

    if config is None:
        config = MLSummarisationConfig()

    original_word_count = len(tokenise_words(text))

    # Step 1: Chunk
    logger.info("chunking_document", length=len(text))
    chunks = chunk_document(
        text,
        max_chunk_tokens=config.max_chunk_tokens,
        overlap_tokens=config.chunk_overlap_tokens,
    )
    logger.info("document_chunked", num_chunks=len(chunks))

    # Step 2: BigBird-PEGASUS per-chunk summarisation
    chunk_summaries: list[str] = []
    section_summaries: list[SectionSummary] = []

    for chunk in chunks:
        logger.info("summarising_chunk", chunk_id=chunk.chunk_id)
        chunk_summary = _summarise_chunk_bigbird(
            chunk.text,
            max_output_tokens=config.max_output_tokens,
            num_beams=config.num_beams,
            length_penalty=config.length_penalty,
        )
        chunk_summaries.append(chunk_summary)

        if config.include_section_summaries:
            section_summaries.append(SectionSummary(
                section_id=chunk.chunk_id,
                section_title=chunk.detected_heading,
                summary_text=chunk_summary,
                word_count=len(tokenise_words(chunk_summary)),
                source_char_range=[chunk.char_start, chunk.char_end],
            ))

    # Step 3: Consolidate or refine
    key_insights: list[str] = []
    llama_refined = False

    if config.refine_with_llama and _registry._llama_loaded:
        logger.info("refining_with_llama")
        final_summary, key_insights = _refine_with_llama(
            chunk_summaries,
            max_new_tokens=config.llama_max_new_tokens,
            temperature=config.llama_temperature,
        )
        llama_refined = True
    else:
        # Simple concatenation with deduplication for final summary
        final_summary = _consolidate_chunk_summaries(chunk_summaries)

    # Step 4: Key insights (if not from LLaMA)
    if not key_insights:
        key_insights = _extract_key_insights_from_summary(final_summary, text)

    # Augment insights with regulatory-specific metadata
    if config.extract_metadata:
        source_sentences = tokenise_sentences(text)
        reg_refs = extract_regulatory_references(text)
        dates = extract_dates_and_deadlines(text, source_sentences)

        # Add notable regulatory refs as insights if not already covered
        for ref in reg_refs[:3]:
            insight = f"References: {ref}"
            if insight not in key_insights:
                key_insights.append(insight)

        # Add deadline insights
        for d in dates[:2]:
            if "deadline" in d.lower() or "--" in d:
                insight = f"Deadline: {d}"
                if insight not in key_insights:
                    key_insights.append(insight)

    # Step 5: Factual consistency
    consistency: ConsistencyScore | None = None
    if config.check_consistency and _registry._nli_loaded:
        logger.info("computing_consistency")
        consistency = compute_consistency(text, final_summary)

    # Compute confidence score
    confidence_score = _compute_confidence(
        final_summary, text, consistency, len(chunks),
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    summary_word_count = len(tokenise_words(final_summary))

    return SummariseResponse(
        summary=final_summary,
        key_insights=key_insights,
        confidence_score=round(confidence_score, 4),
        section_summaries=section_summaries if config.include_section_summaries else [],
        consistency=consistency,
        metadata={
            "mode_used": "bigbird_llama" if llama_refined else "bigbird",
            "num_chunks": len(chunks),
            "original_length_chars": len(text),
            "original_word_count": original_word_count,
            "summary_word_count": summary_word_count,
            "compression_ratio": round(
                summary_word_count / original_word_count
                if original_word_count > 0
                else 0.0,
                4,
            ),
            "processing_time_ms": round(elapsed_ms, 2),
            "llama_refined": llama_refined,
        },
    )


def _consolidate_chunk_summaries(chunk_summaries: list[str]) -> str:
    """
    Merge chunk summaries into a single coherent text.

    Removes duplicate sentences that may appear due to chunk overlap.
    """
    if len(chunk_summaries) == 1:
        return chunk_summaries[0]

    all_sentences: list[str] = []
    seen: set[str] = set()

    for summary in chunk_summaries:
        for sentence in tokenise_sentences(summary):
            # Normalise for dedup
            normalised = " ".join(sentence.lower().split())
            if normalised not in seen:
                all_sentences.append(sentence)
                seen.add(normalised)

    return " ".join(all_sentences)


def _compute_confidence(
    summary: str,
    source: str,
    consistency: ConsistencyScore | None,
    num_chunks: int,
) -> float:
    """
    Compute an overall confidence score for the summary.

    Factors:
    - Factual consistency score (if available): 50% weight
    - Compression quality (not too aggressive, not too verbose): 25%
    - Coverage heuristic (summary length relative to chunks): 25%
    """
    score = 0.0

    # Consistency component (50%)
    if consistency is not None:
        score += 0.5 * consistency.overall_score
    else:
        score += 0.35  # default moderate confidence without NLI

    # Compression quality (25%)
    source_words = len(tokenise_words(source))
    summary_words = len(tokenise_words(summary))
    if source_words > 0:
        ratio = summary_words / source_words
        # Ideal compression: 3-15% for long docs
        if 0.03 <= ratio <= 0.15:
            score += 0.25
        elif 0.01 <= ratio <= 0.25:
            score += 0.15
        else:
            score += 0.05

    # Coverage heuristic (25%)
    summary_sentences = len(tokenise_sentences(summary))
    if num_chunks > 0 and summary_sentences > 0:
        coverage = min(summary_sentences / num_chunks, 3.0) / 3.0
        score += 0.25 * coverage

    return min(score, 1.0)
