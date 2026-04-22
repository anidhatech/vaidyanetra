"""
CoNLL-format data loader and HuggingFace Dataset builder.

Reads annotated NER data in standard CoNLL column format, tokenises
it with a HuggingFace tokeniser (handling sub-word alignment), and
produces ``datasets.Dataset`` objects ready for the HuggingFace Trainer.

Expected CoNLL format
---------------------
Each line contains a whitespace-separated token and its BIO label.
Sentences are separated by blank lines::

    Patient O
    Rajesh B-PERSON_NAME
    Kumar I-PERSON_NAME
    Aadhaar O
    2345 B-AADHAAR
    6789 I-AADHAAR
    0123 I-AADHAAR

    Next O
    sentence O
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from datasets import Dataset, DatasetDict, Features, Sequence as HFSequence, Value
from transformers import PreTrainedTokenizerBase

from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

logger = logging.getLogger(__name__)


# ── Raw CoNLL parser ──────────────────────────────────────────────────


def parse_conll_file(
    path: str | Path,
    schema: LabelSchema,
) -> list[dict[str, list[str | int]]]:
    """
    Parse a CoNLL-format file into a list of sentence dictionaries.

    Each dictionary contains:

    * ``tokens`` -- list of token strings.
    * ``ner_tags`` -- list of BIO label strings.
    * ``ner_tag_ids`` -- list of integer label IDs.

    Args:
        path: Path to the CoNLL file.
        schema: Label schema for encoding tag strings to IDs.

    Returns:
        A list of sentence dictionaries.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If a line contains an unknown BIO label.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CoNLL file not found: {path}")

    sentences: list[dict[str, list[str | int]]] = []
    current_tokens: list[str] = []
    current_tags: list[str] = []

    with open(path, encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()

            # Skip comment lines (some CoNLL dialects use -DOCSTART-)
            if line.startswith("-DOCSTART-") or line.startswith("#"):
                continue

            # Blank line = sentence boundary
            if not line:
                if current_tokens:
                    tag_ids = []
                    for tag in current_tags:
                        if tag not in schema.label_to_id:
                            raise ValueError(
                                f"Unknown label '{tag}' at line {line_num} "
                                f"in {path}. Valid labels: {schema.label_list}"
                            )
                        tag_ids.append(schema.label_to_id[tag])

                    sentences.append({
                        "tokens": current_tokens,
                        "ner_tags": current_tags,
                        "ner_tag_ids": tag_ids,
                    })
                    current_tokens = []
                    current_tags = []
                continue

            parts = line.split()
            if len(parts) < 2:
                logger.warning(
                    "Skipping malformed line %d in %s: '%s'",
                    line_num, path, line,
                )
                continue

            token = parts[0]
            tag = parts[-1]  # last column is the NER tag
            current_tokens.append(token)
            current_tags.append(tag)

    # Flush the last sentence if the file doesn't end with a blank line
    if current_tokens:
        tag_ids = [schema.label_to_id[t] for t in current_tags]
        sentences.append({
            "tokens": current_tokens,
            "ner_tags": current_tags,
            "ner_tag_ids": tag_ids,
        })

    logger.info(
        "Parsed %d sentences from %s",
        len(sentences), path,
    )
    return sentences


# ── Label distribution analysis ──────────────────────────────────────


def compute_label_distribution(
    sentences: list[dict[str, list[Any]]],
) -> dict[str, int]:
    """
    Count the occurrence of each BIO label across all sentences.

    Args:
        sentences: List of sentence dictionaries (from :func:`parse_conll_file`).

    Returns:
        A dictionary mapping label strings to their total counts.
    """
    counter: Counter[str] = Counter()
    for sent in sentences:
        counter.update(sent["ner_tags"])
    return dict(counter.most_common())


def compute_entity_distribution(
    sentences: list[dict[str, list[Any]]],
    schema: LabelSchema,
) -> dict[str, int]:
    """
    Count the number of entity spans per entity type.

    An entity span starts at a ``B-`` tag and continues through
    consecutive ``I-`` tags of the same type.

    Args:
        sentences: List of sentence dictionaries.
        schema: The label schema.

    Returns:
        A dictionary mapping entity type names to span counts.
    """
    counts: Counter[str] = Counter()
    for sent in sentences:
        for tag in sent["ner_tags"]:
            if schema.is_begin(tag):
                etype = schema.get_entity_type(tag)
                if etype:
                    counts[etype] += 1
    return dict(counts.most_common())


# ── Sub-word alignment and tokenisation ───────────────────────────────


def _align_labels_to_tokens(
    word_ids: list[int | None],
    word_labels: list[int],
    label_all_tokens: bool,
    schema: LabelSchema,
) -> list[int]:
    """
    Align word-level NER labels to sub-word token positions.

    For models that use sub-word tokenisation (WordPiece, BPE), each
    word may be split into multiple tokens.  This function assigns:

    * The original label to the *first* sub-word of each word.
    * ``-100`` (ignored by the loss function) to special tokens
      (``[CLS]``, ``[SEP]``, padding) and, when
      ``label_all_tokens=False``, to non-first sub-words.
    * The corresponding ``I-`` label to non-first sub-words when
      ``label_all_tokens=True`` and the word has a ``B-`` tag.

    Args:
        word_ids: Output of ``tokenizer(...).word_ids()`` -- maps each
            sub-word position to its originating word index, or ``None``
            for special tokens.
        word_labels: Integer label IDs for each word in the original
            sentence.
        label_all_tokens: Whether to propagate labels to all sub-words.
        schema: Label schema for B-to-I conversion.

    Returns:
        A list of integer label IDs aligned to the sub-word token
        positions. ``-100`` marks positions that should be ignored
        during loss computation.
    """
    aligned: list[int] = []
    previous_word_idx: int | None = None

    for word_idx in word_ids:
        # Special tokens ([CLS], [SEP], [PAD])
        if word_idx is None:
            aligned.append(-100)
            previous_word_idx = word_idx
            continue

        # First sub-word of this word
        if word_idx != previous_word_idx:
            aligned.append(word_labels[word_idx])
        else:
            # Non-first sub-word
            if label_all_tokens:
                original_label_id = word_labels[word_idx]
                original_label = schema.id_to_label.get(original_label_id, "O")
                if schema.is_begin(original_label):
                    etype = schema.get_entity_type(original_label)
                    if etype:
                        aligned.append(schema.label_to_id[f"I-{etype}"])
                    else:
                        aligned.append(original_label_id)
                else:
                    aligned.append(original_label_id)
            else:
                aligned.append(-100)

        previous_word_idx = word_idx

    return aligned


# ── Main data-loader class ────────────────────────────────────────────


class CoNLLDataLoader:
    """
    Loads CoNLL-format NER data into HuggingFace Datasets.

    Handles:

    1. Parsing raw CoNLL files.
    2. Sub-word tokenisation with label alignment.
    3. Building ``datasets.Dataset`` objects compatible with the
       HuggingFace Trainer.
    4. Label distribution reporting for data diagnostics.

    Args:
        tokenizer: A HuggingFace tokeniser instance.
        schema: The BIO label schema.
        max_seq_length: Maximum number of tokens per input sequence.
        label_all_tokens: Propagate labels to all sub-word tokens.
        doc_stride: Overlap stride for long-document windowing.

    Example::

        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        schema = LabelSchema()
        loader = CoNLLDataLoader(tokenizer, schema, max_seq_length=512)
        ds = loader.load("data/train.conll")
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        schema: LabelSchema,
        max_seq_length: int = 512,
        label_all_tokens: bool = False,
        doc_stride: int = 128,
    ) -> None:
        self._tokenizer = tokenizer
        self._schema = schema
        self._max_seq_length = max_seq_length
        self._label_all_tokens = label_all_tokens
        self._doc_stride = doc_stride

    def load(self, path: str | Path) -> Dataset:
        """
        Load a CoNLL file and return a tokenised HuggingFace Dataset.

        Args:
            path: Path to the CoNLL file.

        Returns:
            A ``datasets.Dataset`` with columns ``input_ids``,
            ``attention_mask``, and ``labels``.
        """
        sentences = parse_conll_file(path, self._schema)
        return self._sentences_to_dataset(sentences)

    def load_splits(
        self,
        train_path: str | Path,
        val_path: str | Path,
        test_path: str | Path | None = None,
    ) -> DatasetDict:
        """
        Load train, validation, and optionally test splits.

        Args:
            train_path: Path to training data.
            val_path: Path to validation data.
            test_path: Path to test data (omit to exclude).

        Returns:
            A ``DatasetDict`` with ``"train"``, ``"validation"``, and
            optionally ``"test"`` keys.
        """
        splits: dict[str, Dataset] = {
            "train": self.load(train_path),
            "validation": self.load(val_path),
        }
        if test_path is not None:
            splits["test"] = self.load(test_path)

        return DatasetDict(splits)

    def load_from_sentences(
        self,
        sentences: list[dict[str, list[Any]]],
    ) -> Dataset:
        """
        Convert pre-parsed sentence dictionaries into a Dataset.

        Useful for cross-validation where sentences are split in memory.

        Args:
            sentences: List of sentence dictionaries with ``tokens``
                and ``ner_tag_ids`` keys.

        Returns:
            A tokenised ``datasets.Dataset``.
        """
        return self._sentences_to_dataset(sentences)

    def report_distribution(self, path: str | Path) -> dict[str, Any]:
        """
        Parse a CoNLL file and return label/entity distribution stats.

        Args:
            path: Path to the CoNLL file.

        Returns:
            A dictionary with ``"label_distribution"`` and
            ``"entity_distribution"`` sub-dictionaries.
        """
        sentences = parse_conll_file(path, self._schema)
        return {
            "num_sentences": len(sentences),
            "num_tokens": sum(len(s["tokens"]) for s in sentences),
            "label_distribution": compute_label_distribution(sentences),
            "entity_distribution": compute_entity_distribution(
                sentences, self._schema
            ),
        }

    # ── Internal helpers ──────────────────────────────────────────

    def _sentences_to_dataset(
        self,
        sentences: list[dict[str, list[Any]]],
    ) -> Dataset:
        """Tokenise and align labels for a list of sentence dicts."""
        all_input_ids: list[list[int]] = []
        all_attention_masks: list[list[int]] = []
        all_labels: list[list[int]] = []

        for sent in sentences:
            tokens: list[str] = sent["tokens"]
            tag_ids: list[int] = sent["ner_tag_ids"]

            encoding = self._tokenizer(
                tokens,
                is_split_into_words=True,
                max_length=self._max_seq_length,
                padding="max_length",
                truncation=True,
                return_tensors=None,
            )

            word_ids = encoding.word_ids()
            aligned_labels = _align_labels_to_tokens(
                word_ids=word_ids,
                word_labels=tag_ids,
                label_all_tokens=self._label_all_tokens,
                schema=self._schema,
            )

            all_input_ids.append(encoding["input_ids"])
            all_attention_masks.append(encoding["attention_mask"])
            all_labels.append(aligned_labels)

        return Dataset.from_dict({
            "input_ids": all_input_ids,
            "attention_mask": all_attention_masks,
            "labels": all_labels,
        })
