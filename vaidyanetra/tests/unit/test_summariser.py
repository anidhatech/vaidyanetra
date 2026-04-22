"""
Unit tests for the VaidyaNetra summariser engine.

Validates extractive summarisation, sentence count control,
structured extraction of regulatory references and dates,
and compression ratio calculation.
"""

from __future__ import annotations

import pytest

from vaidyanetra.services.summariser.services.summariser import (
    SummarisationConfig,
    extract_dates_and_deadlines,
    extract_regulatory_references,
    summarise_text,
    tokenise_sentences,
)


# -- Sample texts for testing ------------------------------------------------

_MULTI_SENTENCE_TEXT = (
    "The Ministry of Health and Family Welfare has issued new guidelines. "
    "All clinical establishments must adopt electronic health records. "
    "The deadline for compliance is 31 March 2026. "
    "Non-compliance will attract penalties under Section 40 of the Act. "
    "Hospitals accredited by NABH are required to comply within the first phase. "
    "The guidelines emphasize the importance of data security and patient privacy. "
    "Training programmes should be established for healthcare workers. "
    "The Central Government will provide financial support for implementation. "
    "State governments are directed to coordinate with district authorities. "
    "Regular audits will be conducted to ensure adherence to the standards."
)


class TestSummariseBasic:
    """Tests for core summarisation functionality."""

    def test_summarise_basic(self) -> None:
        """Multi-sentence text produces a non-empty summary shorter than the original."""
        result = summarise_text(_MULTI_SENTENCE_TEXT)

        assert result.summary_text != ""
        assert result.word_count > 0
        assert result.word_count <= result.original_word_count
        assert result.sentence_count > 0
        assert result.processing_time_ms >= 0.0

    def test_summarise_returns_summary_result(self) -> None:
        """Return type has all expected fields populated."""
        result = summarise_text(_MULTI_SENTENCE_TEXT)

        assert hasattr(result, "summary_text")
        assert hasattr(result, "word_count")
        assert hasattr(result, "original_word_count")
        assert hasattr(result, "compression_ratio")
        assert hasattr(result, "sentence_count")


class TestSummariseNumSentences:
    """Tests for num_sentences parameter control."""

    def test_summarise_num_sentences_respected(self) -> None:
        """Requesting fewer sentences produces a shorter summary."""
        config_2 = SummarisationConfig(num_sentences=2, extract_metadata=False)
        config_5 = SummarisationConfig(num_sentences=5, extract_metadata=False)

        result_2 = summarise_text(_MULTI_SENTENCE_TEXT, config=config_2)
        result_5 = summarise_text(_MULTI_SENTENCE_TEXT, config=config_5)

        assert result_2.sentence_count <= 2
        assert result_5.sentence_count <= 5
        assert result_2.word_count <= result_5.word_count

    def test_summarise_single_sentence_config(self) -> None:
        """Requesting 1 sentence returns exactly 1 sentence."""
        config = SummarisationConfig(num_sentences=1, extract_metadata=False)
        result = summarise_text(_MULTI_SENTENCE_TEXT, config=config)

        assert result.sentence_count == 1
        assert result.word_count > 0


class TestSummariseEmptyText:
    """Tests for empty or minimal input text."""

    def test_summarise_empty_text(self) -> None:
        """Empty text returns an empty summary with zero counts."""
        result = summarise_text("")

        assert result.summary_text == ""
        assert result.word_count == 0
        assert result.sentence_count == 0
        assert result.compression_ratio == 0.0

    def test_summarise_whitespace_only(self) -> None:
        """Whitespace-only text returns an empty summary."""
        result = summarise_text("   \n\t  ")

        assert result.summary_text == ""
        assert result.sentence_count == 0


class TestSummariseSingleSentence:
    """Tests for single-sentence input."""

    def test_summarise_single_sentence(self) -> None:
        """A single sentence is returned as the summary itself."""
        text = "The hospital implemented a new electronic records system."
        config = SummarisationConfig(num_sentences=5, extract_metadata=False)
        result = summarise_text(text, config=config)

        assert result.sentence_count == 1
        assert result.summary_text.strip() != ""
        assert result.compression_ratio == 1.0


class TestExtractRegulatoryRefs:
    """Tests for regulatory reference extraction."""

    def test_extract_regulatory_refs(self) -> None:
        """Text containing Act names returns those references."""
        text = (
            "Under the Clinical Establishments Act, 2010 and the "
            "Digital Information Security in Healthcare Act (DISHA Bill 2018), "
            "all facilities must comply. "
            "Section 12(1)(a) read with Section 40 apply."
        )
        refs = extract_regulatory_references(text)

        assert len(refs) >= 1
        found_act = any("Act" in ref or "Bill" in ref for ref in refs)
        assert found_act, f"Expected Act/Bill references, got: {refs}"

    def test_extract_section_references(self) -> None:
        """Section references like 'Section 12(1)(a)' are extracted."""
        text = "As per Section 12(1)(a) of the Act, compliance is mandatory."
        refs = extract_regulatory_references(text)

        section_refs = [r for r in refs if "Section" in r]
        assert len(section_refs) >= 1

    def test_extract_no_references(self) -> None:
        """Text without regulatory language returns an empty list."""
        text = "The weather was pleasant and the flowers were blooming."
        refs = extract_regulatory_references(text)

        assert refs == []


class TestExtractDates:
    """Tests for date and deadline extraction."""

    def test_extract_dates_from_text(self) -> None:
        """Text with dates in DD/MM/YYYY format returns them."""
        text = (
            "The compliance deadline is 31/03/2026. "
            "The previous notification was dated 15/01/2025."
        )
        sentences = tokenise_sentences(text)
        dates = extract_dates_and_deadlines(text, sentences)

        assert len(dates) >= 1

    def test_extract_dates_iso_format(self) -> None:
        """ISO-format dates (YYYY-MM-DD) are also extracted."""
        text = "Effective from 2026-03-31 all hospitals must comply."
        sentences = tokenise_sentences(text)
        dates = extract_dates_and_deadlines(text, sentences)

        assert len(dates) >= 1


class TestCompressionRatio:
    """Tests for compression ratio correctness."""

    def test_compression_ratio_is_correct(self) -> None:
        """Compression ratio equals summary words / original words."""
        config = SummarisationConfig(num_sentences=2, extract_metadata=False)
        result = summarise_text(_MULTI_SENTENCE_TEXT, config=config)

        expected_ratio = result.word_count / result.original_word_count
        assert abs(result.compression_ratio - round(expected_ratio, 4)) < 0.01

    def test_compression_ratio_bounded(self) -> None:
        """Compression ratio is between 0.0 and 1.0 inclusive."""
        result = summarise_text(_MULTI_SENTENCE_TEXT)

        assert 0.0 <= result.compression_ratio <= 1.0

    def test_full_text_ratio_is_one_or_less(self) -> None:
        """Requesting more sentences than available yields ratio <= 1.0."""
        config = SummarisationConfig(num_sentences=100, extract_metadata=False)
        result = summarise_text(_MULTI_SENTENCE_TEXT, config=config)

        assert result.compression_ratio <= 1.0
