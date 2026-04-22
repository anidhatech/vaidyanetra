"""
Core extractive summarisation engine for VaidyaNetra.

Generates summaries of medical and regulatory documents using TF-IDF-based
sentence scoring. The algorithm does not require any external LLM dependency,
making it suitable for offline or air-gapped deployments.

Algorithm overview
------------------
1. **Sentence tokenisation** -- split text into sentences using
   punctuation-aware regex.
2. **Word frequency analysis** -- compute term frequencies after
   stop-word removal and lowercasing.
3. **TF-IDF sentence scoring** -- score each sentence by the sum of
   its constituent word TF-IDF values, normalised by sentence length.
4. **Top-N selection** -- select the highest-scoring sentences and
   return them in their original document order.

The module also provides structured extraction helpers for:

* **Key findings** -- sentences containing indicator phrases such as
  "found that", "concluded", "results show".
* **Recommendations** -- sentences containing "recommend", "should",
  "advise", "suggested".
* **Regulatory references** -- Indian legislative act names, section
  numbers, gazette notification IDs.
* **Dates / deadlines** -- dates in common Indian and ISO formats.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from vaidyanetra.services.summariser.schemas import SummaryResult


# -- Stop words (English) ---------------------------------------------------
# Compact set of high-frequency function words that carry little
# informational value for scoring.

_STOP_WORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "aren't", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can",
    "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "doing", "don't", "down", "during", "each", "few", "for",
    "from", "further", "get", "got", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how",
    "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is",
    "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most",
    "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on",
    "once", "only", "or", "other", "ought", "our", "ours", "ourselves",
    "out", "over", "own", "same", "shan't", "she", "she'd", "she'll",
    "she's", "should", "shouldn't", "so", "some", "such", "than", "that",
    "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until",
    "up", "upon", "us", "very", "was", "wasn't", "we", "we'd", "we'll",
    "we're", "we've", "were", "weren't", "what", "what's", "when",
    "when's", "where", "where's", "which", "while", "who", "who's",
    "whom", "why", "why's", "will", "with", "won't", "would", "wouldn't",
    "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves", "also", "just", "shall", "may", "might",
    "still", "already", "even", "though", "although", "however", "yet",
    "therefore", "thus", "hence", "since", "whether", "either", "neither",
    "nor", "both", "each", "every", "another", "much", "many", "several",
    "few", "less", "least", "more", "most", "enough", "such", "rather",
    "quite", "well", "etc", "ie", "eg", "viz", "vs",
})


# -- Sentence tokenisation --------------------------------------------------

_SENTENCE_RE = re.compile(
    r"(?<=[.!?])"        # lookbehind for sentence-ending punctuation
    r"(?:\s+)"           # one or more whitespace characters
    r"(?=[A-Z0-9\(\[])", # lookahead for start of next sentence
)

_WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*")


def tokenise_sentences(text: str) -> list[str]:
    """
    Split text into sentences using punctuation-aware regex.

    Handles common abbreviations (Mr., Dr., etc.) by requiring the
    next character after the split point to be uppercase or a digit.

    Args:
        text: Input text to split.

    Returns:
        List of sentence strings with leading/trailing whitespace
        stripped. Empty strings are excluded.
    """
    raw_sentences = _SENTENCE_RE.split(text.strip())
    return [s.strip() for s in raw_sentences if s.strip()]


def tokenise_words(text: str) -> list[str]:
    """
    Extract word tokens from text, lowercased.

    Uses a regex that matches alphanumeric words including
    hyphenated and apostrophe-containing forms (e.g. "well-known",
    "don't").

    Args:
        text: Input text to tokenise.

    Returns:
        List of lowercased word tokens.
    """
    return [w.lower() for w in _WORD_RE.findall(text)]


# -- TF-IDF computation -----------------------------------------------------


def _compute_word_frequencies(
    sentences: list[str],
) -> tuple[Counter[str], dict[str, int]]:
    """
    Compute term frequencies and document frequencies across sentences.

    Each sentence is treated as a "document" for IDF computation.
    Stop words are excluded from both counts.

    Args:
        sentences: List of sentence strings.

    Returns:
        A tuple of ``(term_frequency_counter, document_frequency_dict)``
        where document frequency counts how many sentences contain
        each word.
    """
    tf: Counter[str] = Counter()
    df: dict[str, int] = {}

    for sentence in sentences:
        words = tokenise_words(sentence)
        content_words = [w for w in words if w not in _STOP_WORDS]
        tf.update(content_words)

        # Document frequency: count each word once per sentence
        unique_words = set(content_words)
        for word in unique_words:
            df[word] = df.get(word, 0) + 1

    return tf, df


def _score_sentences(
    sentences: list[str],
    tf: Counter[str],
    df: dict[str, int],
    num_documents: int,
) -> list[float]:
    """
    Score each sentence using TF-IDF weighting.

    The score for a sentence is the sum of TF-IDF values for each
    non-stop word, normalised by the number of content words in the
    sentence to avoid bias toward longer sentences.

    Args:
        sentences: List of sentence strings.
        tf: Global term frequency counter.
        df: Document frequency dictionary.
        num_documents: Total number of sentences (documents).

    Returns:
        List of float scores, one per sentence, in the same order
        as the input.
    """
    scores: list[float] = []

    for sentence in sentences:
        words = tokenise_words(sentence)
        content_words = [w for w in words if w not in _STOP_WORDS]

        if not content_words:
            scores.append(0.0)
            continue

        sentence_score = 0.0
        for word in content_words:
            word_tf = tf.get(word, 0)
            word_df = df.get(word, 1)
            idf = math.log((num_documents + 1) / (word_df + 1)) + 1.0
            sentence_score += word_tf * idf

        # Normalise by number of content words
        scores.append(sentence_score / len(content_words))

    return scores


# -- Structured extraction --------------------------------------------------

# Key-finding indicator phrases
_FINDING_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:found\s+that|concluded\s+that|results?\s+(?:show|indicate|"
        r"demonstrate|suggest|reveal)|it\s+(?:is|was)\s+(?:observed|noted|"
        r"established|determined)|analysis\s+(?:shows?|indicates?|reveals?)|"
        r"data\s+(?:shows?|indicates?|suggests?)|evidence\s+(?:shows?|"
        r"suggests?|indicates?)|study\s+(?:shows?|finds?|reveals?)|"
        r"key\s+finding|significant(?:ly)?|notably|importantly)\b",
        re.IGNORECASE,
    ),
]

# Recommendation indicator phrases
_RECOMMENDATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:recommend(?:s|ed|ation)?|should|advised?|suggest(?:s|ed|ion)?|"
        r"propose[sd]?|urge[sd]?|encourage[sd]?|direct(?:s|ed)?(?:\s+to)|"
        r"mandate[sd]?|require[sd]?(?:\s+to)|obligat(?:e[sd]?|ory|ion)|"
        r"must\s+(?:be|ensure|comply|implement|establish|adopt))\b",
        re.IGNORECASE,
    ),
]

# Regulatory reference patterns for Indian legislation
_REGULATORY_RE = re.compile(
    r"(?:"
    # Act/Bill with year: "Clinical Establishments Act, 2010"
    r"\b[A-Z][A-Za-z\s]+(?:Act|Bill|Ordinance|Regulation|Rules?|Code|"
    r"Guidelines?|Notification|Order|Circular|Standard)"
    r"(?:[,\s]+(?:19|20)\d{2})?"
    r"|"
    # Section references: "Section 12(1)(a)"
    r"\bSections?\s+\d+(?:\([a-zA-Z0-9]+\))*(?:\s*(?:read\s+with|r/w)\s+"
    r"Sections?\s+\d+(?:\([a-zA-Z0-9]+\))*)?"
    r"|"
    # Gazette notification IDs: "S.O. 1234(E)", "G.S.R. 456(E)"
    r"\b(?:S\.O\.|G\.S\.R\.|F\.No\.)\s*\d+(?:\([A-Z]\))?"
    r"|"
    # Rule references: "Rule 5"
    r"\bRules?\s+\d+(?:\([a-zA-Z0-9]+\))*"
    r"|"
    # Schedule references: "Schedule I", "Annexure-III"
    r"\b(?:Schedule|Annexure|Appendix)[\s\-]*[IVXLCDM]+\b"
    r")",
    re.MULTILINE,
)

# Date patterns (Indian and ISO formats)
_DATE_RE = re.compile(
    r"\b(?:"
    # DD-MM-YYYY / DD/MM/YYYY / DD.MM.YYYY
    r"(?:0[1-9]|[12]\d|3[01])[\-/.](?:0[1-9]|1[0-2])[\-/.]\d{4}"
    r"|"
    # DD Month YYYY (full or abbreviated)
    r"(?:0?[1-9]|[12]\d|3[01])\s+"
    r"(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December|"
    r"Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"\s+\d{4}"
    r"|"
    # YYYY-MM-DD (ISO 8601)
    r"\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
    r")\b",
    re.IGNORECASE,
)

# Deadline indicator patterns (date preceded/followed by deadline language)
_DEADLINE_CONTEXT_RE = re.compile(
    r"\b(?:deadline|due\s+(?:date|by|on)|by\s+(?:the\s+)?end\s+of|"
    r"not\s+later\s+than|on\s+or\s+before|effective\s+(?:from|date)|"
    r"with\s+effect\s+from|w\.?e\.?f\.?|valid\s+(?:until|till|up\s+to)|"
    r"expires?\s+on|expiry\s+date|comply\s+(?:by|before|within)|"
    r"implement(?:ed)?\s+(?:by|before|within))\b",
    re.IGNORECASE,
)


def extract_key_findings(sentences: list[str]) -> list[str]:
    """
    Extract sentences that express key findings or conclusions.

    Identifies sentences containing indicator phrases such as
    "found that", "results show", "analysis indicates", etc.

    Args:
        sentences: List of sentence strings to search.

    Returns:
        List of sentences classified as key findings, preserving
        original order. Duplicate sentences are excluded.
    """
    findings: list[str] = []
    seen: set[str] = set()

    for sentence in sentences:
        if sentence in seen:
            continue
        for pattern in _FINDING_PATTERNS:
            if pattern.search(sentence):
                findings.append(sentence)
                seen.add(sentence)
                break

    return findings


def extract_recommendations(sentences: list[str]) -> list[str]:
    """
    Extract sentences that express recommendations or directives.

    Identifies sentences containing phrases like "recommend",
    "should", "must ensure", "mandated", etc.

    Args:
        sentences: List of sentence strings to search.

    Returns:
        List of sentences classified as recommendations, preserving
        original order.
    """
    recommendations: list[str] = []
    seen: set[str] = set()

    for sentence in sentences:
        if sentence in seen:
            continue
        for pattern in _RECOMMENDATION_PATTERNS:
            if pattern.search(sentence):
                recommendations.append(sentence)
                seen.add(sentence)
                break

    return recommendations


def extract_regulatory_references(text: str) -> list[str]:
    """
    Extract regulatory references from the full document text.

    Matches Indian legislative act names (with optional year),
    section numbers, gazette notification IDs, rule references,
    and schedule/annexure references.

    Args:
        text: Full document text to scan.

    Returns:
        De-duplicated list of regulatory reference strings in the
        order they first appear.
    """
    matches: list[str] = []
    seen: set[str] = set()

    for match in _REGULATORY_RE.finditer(text):
        ref = match.group().strip()
        normalised = " ".join(ref.split())
        if normalised and normalised not in seen:
            matches.append(normalised)
            seen.add(normalised)

    return matches


def extract_dates_and_deadlines(
    text: str, sentences: list[str]
) -> list[str]:
    """
    Extract dates and deadlines from the document.

    Finds all date occurrences and marks those appearing in sentences
    with deadline-related language (e.g. "comply by", "deadline",
    "effective from") as deadlines.

    Args:
        text: Full document text.
        sentences: Tokenised sentences for context analysis.

    Returns:
        List of date/deadline strings. Deadlines include surrounding
        context for clarity.
    """
    results: list[str] = []
    seen: set[str] = set()

    # Find sentences with deadline context and extract dates from them
    for sentence in sentences:
        if _DEADLINE_CONTEXT_RE.search(sentence):
            dates_in_sentence = _DATE_RE.findall(sentence)
            for date_str in dates_in_sentence:
                # Truncate sentence for concise output
                truncated = sentence.strip()
                if len(truncated) > 150:
                    truncated = truncated[:147] + "..."
                entry = f"{date_str} -- {truncated}"
                if entry not in seen:
                    results.append(entry)
                    seen.add(entry)

    # Also include standalone dates not already captured
    for match in _DATE_RE.finditer(text):
        date_str = match.group()
        if date_str not in seen and not any(
            date_str in r for r in results
        ):
            results.append(date_str)
            seen.add(date_str)

    return results


# -- Main summarisation function ---------------------------------------------


@dataclass
class SummarisationConfig:
    """
    Configuration parameters for a single summarisation run.

    Attributes:
        num_sentences: Number of top sentences to select for the
            summary.
        extract_metadata: Whether to run structured extraction
            (findings, recommendations, regulatory refs, dates).
    """

    num_sentences: int = 5
    extract_metadata: bool = True


def summarise_text(
    text: str,
    *,
    config: Optional[SummarisationConfig] = None,
) -> SummaryResult:
    """
    Generate an extractive summary of the given text using TF-IDF
    sentence scoring.

    The function tokenises the text into sentences, computes TF-IDF
    scores for each sentence, selects the top-N highest-scoring
    sentences, and returns them in their original document order.

    Optionally performs structured extraction of key findings,
    recommendations, regulatory references, and dates/deadlines.

    Args:
        text: Source text to summarise. Must contain at least one
            sentence.
        config: Optional summarisation parameters. Uses defaults
            when ``None``.

    Returns:
        A :class:`SummaryResult` containing the summary text,
        extracted metadata, and processing statistics.
    """
    start_time = time.perf_counter()

    if config is None:
        config = SummarisationConfig()

    # Tokenise into sentences
    sentences = tokenise_sentences(text)

    if not sentences:
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        original_words = len(tokenise_words(text))
        return SummaryResult(
            summary_text="",
            word_count=0,
            original_word_count=original_words,
            compression_ratio=0.0,
            sentence_count=0,
            processing_time_ms=round(elapsed_ms, 2),
        )

    # Compute TF-IDF
    tf, df = _compute_word_frequencies(sentences)
    scores = _score_sentences(sentences, tf, df, len(sentences))

    # Select top-N sentences
    num_to_select = min(config.num_sentences, len(sentences))
    indexed_scores = list(enumerate(scores))
    indexed_scores.sort(key=lambda x: x[1], reverse=True)
    top_indices = sorted(
        [idx for idx, _ in indexed_scores[:num_to_select]]
    )

    # Build summary in original document order
    selected_sentences = [sentences[i] for i in top_indices]
    summary_text = " ".join(selected_sentences)

    # Compute statistics
    original_words = tokenise_words(text)
    summary_words = tokenise_words(summary_text)
    original_word_count = len(original_words)
    summary_word_count = len(summary_words)
    compression_ratio = (
        summary_word_count / original_word_count
        if original_word_count > 0
        else 0.0
    )

    # Structured extraction
    key_findings: list[str] = []
    recommendations: list[str] = []
    regulatory_refs: list[str] = []
    dates_deadlines: list[str] = []

    if config.extract_metadata:
        key_findings = extract_key_findings(sentences)
        recommendations = extract_recommendations(sentences)
        regulatory_refs = extract_regulatory_references(text)
        dates_deadlines = extract_dates_and_deadlines(text, sentences)

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return SummaryResult(
        summary_text=summary_text,
        key_findings=key_findings,
        recommendations=recommendations,
        regulatory_refs=regulatory_refs,
        dates_deadlines=dates_deadlines,
        word_count=summary_word_count,
        original_word_count=original_word_count,
        compression_ratio=round(min(compression_ratio, 1.0), 4),
        sentence_count=len(selected_sentences),
        processing_time_ms=round(elapsed_ms, 2),
    )
