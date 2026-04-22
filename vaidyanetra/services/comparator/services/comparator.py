"""
Core comparison engine for the VaidyaNetra Comparator service.

Compares two text documents line-by-line using Python's :mod:`difflib`
module, classifying each difference as an addition, deletion, or
modification.  Produces a structured :class:`ComparisonReport` with
per-entry detail and an overall similarity score.

The engine supports:

* **Line-level diffing** via :func:`difflib.SequenceMatcher` opcodes.
* **Fuzzy matching** -- adjacent remove/insert pairs whose similarity
  exceeds a configurable threshold are merged into MODIFIED entries.
* **Section detection** -- lines that look like headings are tracked so
  that each :class:`DiffEntry` can carry the section context.
* **Overall similarity** -- computed with :class:`difflib.SequenceMatcher`
  over the full document text.
"""

from __future__ import annotations

import re
import time
from difflib import SequenceMatcher
from typing import Optional

from vaidyanetra.services.comparator.schemas import (
    ChangeType,
    ComparisonReport,
    DiffEntry,
)

# Regex for detecting section headings.  Matches lines that start with
# optional numbering (e.g. "1.", "2.1") followed by uppercase-initial
# words, or lines that are entirely uppercase with at least two words.
_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:\d+\.?\d*\.?\s+)?[A-Z][A-Za-z\s:]{2,}"  # numbered or title-case
    r"|"
    r"[A-Z][A-Z\s]{4,}"  # ALL-CAPS heading
    r")$"
)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def split_into_sections(
    text: str,
) -> list[tuple[str, str]]:
    """
    Split text into ``(section_name, section_text)`` tuples.

    A new section starts whenever a line matches the heading pattern.
    Text that precedes the first heading is placed in a section named
    ``"Preamble"``.

    Args:
        text: Full document text.

    Returns:
        Ordered list of ``(section_name, section_text)`` pairs.
    """
    sections: list[tuple[str, str]] = []
    current_name = "Preamble"
    current_lines: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped and _HEADING_RE.match(stripped):
            # Flush the previous section
            if current_lines:
                sections.append(
                    (current_name, "\n".join(current_lines))
                )
            current_name = stripped
            current_lines = []
        else:
            current_lines.append(line)

    # Flush the last section
    if current_lines:
        sections.append((current_name, "\n".join(current_lines)))

    return sections


def compute_similarity(a: str, b: str) -> float:
    """
    Compute the similarity ratio between two strings.

    Uses :class:`difflib.SequenceMatcher` with ``autojunk=True``.

    Args:
        a: First string.
        b: Second string.

    Returns:
        A float in the range ``[0.0, 1.0]`` where ``1.0`` means the
        strings are identical.
    """
    if not a and not b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _current_section(
    lines: list[str],
    line_index: int,
) -> Optional[str]:
    """
    Walk backwards from *line_index* to find the most recent heading.

    Args:
        lines: All lines of the document.
        line_index: Current position (0-based).

    Returns:
        The heading text, or ``None`` if no heading precedes the line.
    """
    for idx in range(line_index, -1, -1):
        stripped = lines[idx].strip()
        if stripped and _HEADING_RE.match(stripped):
            return stripped
    return None


# ---------------------------------------------------------------------------
# Main comparison function
# ---------------------------------------------------------------------------


def compare_texts(
    source: str,
    target: str,
    context_lines: int = 3,
    similarity_threshold: float = 0.6,
    source_document_id: str = "",
    target_document_id: str = "",
) -> ComparisonReport:
    """
    Compare two text documents and produce a structured diff report.

    The algorithm works in three phases:

    1. **Opcode generation** -- :class:`difflib.SequenceMatcher` is used
       on the list of lines to produce *equal*, *replace*, *insert*, and
       *delete* opcodes.
    2. **Entry classification** -- each opcode is converted into one or
       more :class:`DiffEntry` objects.  *replace* opcodes are further
       analysed: line pairs whose similarity exceeds
       *similarity_threshold* are classified as MODIFIED; the remainder
       are split into REMOVED + ADDED.
    3. **Context filtering** -- UNCHANGED entries outside the
       *context_lines* window around a change are dropped.

    Args:
        source: Baseline document text.
        target: Revised document text.
        context_lines: Number of unchanged context lines to include
            around each change.
        similarity_threshold: Minimum :func:`compute_similarity` ratio
            for a replaced line pair to be classified as MODIFIED rather
            than a separate deletion and addition.
        source_document_id: Optional identifier for the source document.
        target_document_id: Optional identifier for the target document.

    Returns:
        A :class:`ComparisonReport` containing all diff entries and
        aggregate statistics.
    """
    start_time = time.perf_counter()

    source_lines = source.splitlines()
    target_lines = target.splitlines()

    matcher = SequenceMatcher(None, source_lines, target_lines, autojunk=True)

    # Phase 1 + 2: walk opcodes and build raw entries
    raw_entries: list[DiffEntry] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                src_idx = i1 + offset
                tgt_idx = j1 + offset
                section = _current_section(source_lines, src_idx)
                raw_entries.append(
                    DiffEntry(
                        change_type=ChangeType.UNCHANGED,
                        section=section,
                        line_number_source=src_idx + 1,
                        line_number_target=tgt_idx + 1,
                        source_text=source_lines[src_idx],
                        target_text=target_lines[tgt_idx],
                    )
                )

        elif tag == "replace":
            # Pair up source and target lines for fuzzy matching
            src_count = i2 - i1
            tgt_count = j2 - j1
            paired = min(src_count, tgt_count)

            for offset in range(paired):
                src_idx = i1 + offset
                tgt_idx = j1 + offset
                src_text = source_lines[src_idx]
                tgt_text = target_lines[tgt_idx]
                sim = compute_similarity(src_text, tgt_text)
                section = _current_section(source_lines, src_idx)

                if sim >= similarity_threshold:
                    raw_entries.append(
                        DiffEntry(
                            change_type=ChangeType.MODIFIED,
                            section=section,
                            line_number_source=src_idx + 1,
                            line_number_target=tgt_idx + 1,
                            source_text=src_text,
                            target_text=tgt_text,
                            similarity_score=round(sim, 4),
                        )
                    )
                else:
                    raw_entries.append(
                        DiffEntry(
                            change_type=ChangeType.REMOVED,
                            section=section,
                            line_number_source=src_idx + 1,
                            source_text=src_text,
                        )
                    )
                    tgt_section = _current_section(target_lines, tgt_idx)
                    raw_entries.append(
                        DiffEntry(
                            change_type=ChangeType.ADDED,
                            section=tgt_section,
                            line_number_target=tgt_idx + 1,
                            target_text=tgt_text,
                        )
                    )

            # Remaining unpaired source lines are deletions
            for offset in range(paired, src_count):
                src_idx = i1 + offset
                section = _current_section(source_lines, src_idx)
                raw_entries.append(
                    DiffEntry(
                        change_type=ChangeType.REMOVED,
                        section=section,
                        line_number_source=src_idx + 1,
                        source_text=source_lines[src_idx],
                    )
                )

            # Remaining unpaired target lines are additions
            for offset in range(paired, tgt_count):
                tgt_idx = j1 + offset
                section = _current_section(target_lines, tgt_idx)
                raw_entries.append(
                    DiffEntry(
                        change_type=ChangeType.ADDED,
                        section=section,
                        line_number_target=tgt_idx + 1,
                        target_text=target_lines[tgt_idx],
                    )
                )

        elif tag == "delete":
            for offset in range(i2 - i1):
                src_idx = i1 + offset
                section = _current_section(source_lines, src_idx)
                raw_entries.append(
                    DiffEntry(
                        change_type=ChangeType.REMOVED,
                        section=section,
                        line_number_source=src_idx + 1,
                        source_text=source_lines[src_idx],
                    )
                )

        elif tag == "insert":
            for offset in range(j2 - j1):
                tgt_idx = j1 + offset
                section = _current_section(target_lines, tgt_idx)
                raw_entries.append(
                    DiffEntry(
                        change_type=ChangeType.ADDED,
                        section=section,
                        line_number_target=tgt_idx + 1,
                        target_text=target_lines[tgt_idx],
                    )
                )

    # Phase 3: context filtering -- keep UNCHANGED lines only if they
    # fall within *context_lines* of a change.
    is_change = [
        entry.change_type != ChangeType.UNCHANGED
        for entry in raw_entries
    ]
    keep = [False] * len(raw_entries)

    for idx, changed in enumerate(is_change):
        if changed:
            keep[idx] = True
            # Mark context lines before and after
            for ctx in range(1, context_lines + 1):
                if idx - ctx >= 0:
                    keep[idx - ctx] = True
                if idx + ctx < len(raw_entries):
                    keep[idx + ctx] = True

    entries = [
        entry
        for entry, kept in zip(raw_entries, keep)
        if kept
    ]

    # Aggregate statistics
    additions = sum(
        1 for e in entries if e.change_type == ChangeType.ADDED
    )
    deletions = sum(
        1 for e in entries if e.change_type == ChangeType.REMOVED
    )
    modifications = sum(
        1 for e in entries if e.change_type == ChangeType.MODIFIED
    )
    total_changes = additions + deletions + modifications

    # Overall document similarity
    overall_similarity = compute_similarity(source, target)

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return ComparisonReport(
        source_document_id=source_document_id,
        target_document_id=target_document_id,
        total_changes=total_changes,
        additions=additions,
        deletions=deletions,
        modifications=modifications,
        similarity_score=round(overall_similarity, 4),
        entries=entries,
        processing_time_ms=round(elapsed_ms, 2),
    )
