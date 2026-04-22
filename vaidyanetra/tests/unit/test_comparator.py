"""
Unit tests for the VaidyaNetra comparator engine.

Validates line-level diffing for identical texts, completely different
texts, added lines, removed lines, modified lines, and empty inputs.
"""

from __future__ import annotations

import pytest

from vaidyanetra.services.comparator.services.comparator import (
    compare_texts,
    compute_similarity,
)


class TestIdenticalTexts:
    """Tests for comparing identical documents."""

    def test_identical_texts_similarity(self) -> None:
        """Identical texts return a similarity score of 1.0."""
        text = (
            "Patient Info\n"
            "Name: Rajesh Kumar\n"
            "Diagnosis: Hypertension\n"
            "Treatment: Amlodipine 5mg OD"
        )
        report = compare_texts(text, text)

        assert report.similarity_score == 1.0

    def test_identical_texts_zero_changes(self) -> None:
        """Identical texts have zero additions, deletions, and modifications."""
        text = "Line one.\nLine two.\nLine three."
        report = compare_texts(text, text)

        assert report.total_changes == 0
        assert report.additions == 0
        assert report.deletions == 0
        assert report.modifications == 0

    def test_identical_texts_empty_entries(self) -> None:
        """Identical texts produce no diff entries (context lines are filtered)."""
        text = "Hello world.\nGoodbye world."
        report = compare_texts(text, text)

        assert len(report.entries) == 0


class TestCompletelyDifferentTexts:
    """Tests for comparing entirely different documents."""

    def test_completely_different_low_similarity(self) -> None:
        """Completely different texts return a low similarity score."""
        source = "Alpha beta gamma delta epsilon."
        target = "One two three four five six seven."
        report = compare_texts(source, target)

        assert report.similarity_score < 0.5

    def test_completely_different_has_changes(self) -> None:
        """Completely different texts produce non-zero change counts."""
        source = "First document line one.\nFirst document line two."
        target = "Second document entirely different.\nNothing in common here."
        report = compare_texts(source, target)

        assert report.total_changes > 0


class TestAddedLines:
    """Tests for target documents with extra lines."""

    def test_added_lines_detected(self) -> None:
        """Lines present only in the target are classified as additions."""
        source = "Line one.\nLine two."
        target = "Line one.\nLine two.\nLine three added.\nLine four added."
        report = compare_texts(source, target)

        assert report.additions >= 2
        assert report.similarity_score < 1.0

    def test_added_lines_entries(self) -> None:
        """Added line entries have change_type ADDED and target_text set."""
        source = "Common line."
        target = "Common line.\nNew line appended."
        report = compare_texts(source, target)

        added_entries = [
            e for e in report.entries if e.change_type.value == "added"
        ]
        assert len(added_entries) >= 1
        assert added_entries[0].target_text is not None


class TestRemovedLines:
    """Tests for target documents with missing lines."""

    def test_removed_lines_detected(self) -> None:
        """Lines present only in the source are classified as deletions."""
        source = "Line one.\nLine two.\nLine three.\nLine four."
        target = "Line one.\nLine four."
        report = compare_texts(source, target)

        assert report.deletions >= 1
        assert report.similarity_score < 1.0

    def test_removed_lines_entries(self) -> None:
        """Removed line entries have change_type REMOVED and source_text set."""
        source = "Keep this.\nRemove this.\nKeep this too."
        target = "Keep this.\nKeep this too."
        report = compare_texts(source, target)

        removed_entries = [
            e for e in report.entries if e.change_type.value == "removed"
        ]
        assert len(removed_entries) >= 1
        assert removed_entries[0].source_text is not None


class TestModifiedLines:
    """Tests for lines that are similar but changed between documents."""

    def test_modified_lines_detected(self) -> None:
        """Lines that are similar but not identical are classified as MODIFIED."""
        source = (
            "Patient diagnosed with Type-2 Diabetes.\n"
            "Treatment started on 15/03/2025."
        )
        target = (
            "Patient diagnosed with Type-2 Diabetes Mellitus.\n"
            "Treatment started on 15/03/2025."
        )
        report = compare_texts(source, target)

        modified_entries = [
            e for e in report.entries if e.change_type.value == "modified"
        ]
        assert len(modified_entries) >= 1

    def test_modified_lines_have_similarity_score(self) -> None:
        """Modified entries include a similarity score between 0 and 1."""
        source = "The quick brown fox jumps over the lazy dog."
        target = "The quick brown fox leaps over the lazy dog."
        report = compare_texts(source, target)

        modified_entries = [
            e for e in report.entries if e.change_type.value == "modified"
        ]
        if modified_entries:
            score = modified_entries[0].similarity_score
            assert score is not None
            assert 0.0 < score < 1.0


class TestEmptyTexts:
    """Tests for empty input documents."""

    def test_both_empty_texts(self) -> None:
        """Both texts empty returns similarity 1.0 and zero changes."""
        report = compare_texts("", "")

        assert report.similarity_score == 1.0
        assert report.total_changes == 0
        assert report.additions == 0
        assert report.deletions == 0
        assert report.modifications == 0
        assert len(report.entries) == 0

    def test_source_empty_target_has_content(self) -> None:
        """Empty source with non-empty target yields additions only."""
        report = compare_texts("", "New content added.")

        assert report.additions >= 1
        assert report.deletions == 0
        assert report.similarity_score < 1.0

    def test_target_empty_source_has_content(self) -> None:
        """Non-empty source with empty target yields deletions only."""
        report = compare_texts("Existing content.", "")

        assert report.deletions >= 1
        assert report.additions == 0
        assert report.similarity_score < 1.0


class TestComputeSimilarity:
    """Tests for the compute_similarity helper function."""

    def test_identical_strings(self) -> None:
        """Identical strings have similarity 1.0."""
        assert compute_similarity("hello", "hello") == 1.0

    def test_empty_strings(self) -> None:
        """Two empty strings have similarity 1.0."""
        assert compute_similarity("", "") == 1.0

    def test_different_strings(self) -> None:
        """Different strings have similarity less than 1.0."""
        score = compute_similarity("abcdef", "xyz123")
        assert score < 1.0

    def test_processing_time_recorded(self) -> None:
        """Processing time is a non-negative number in the report."""
        report = compare_texts("Line one.", "Line two.")
        assert report.processing_time_ms >= 0.0
