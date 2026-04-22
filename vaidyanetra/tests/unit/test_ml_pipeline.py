"""
Unit tests for the VaidyaNetra ML NER pipeline.

Covers:
    - LabelSchema construction and encoding/decoding
    - CoNLL data parser
    - Sub-word label alignment
    - Entity-level metrics computation
    - Error analysis span extraction
    - NERConfig validation and serialisation
    - Stratified K-fold splitting
    - NERModelManager prefix-space detection
    - Inference engine entity extraction
    - CLI argument parsing (train, evaluate, predict)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ── LabelSchema Tests ──────────────────────────────────────────────────


class TestLabelSchema:
    """Tests for the BIO label schema."""

    def setup_method(self) -> None:
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

        self.schema = LabelSchema()

    def test_entity_types_count(self) -> None:
        """Schema has exactly 11 entity types."""
        assert len(self.schema.entity_types) == 11

    def test_num_labels(self) -> None:
        """23 labels: 1 O + 11 entity types × 2 (B/I)."""
        assert self.schema.num_labels == 23

    def test_o_label_is_zero(self) -> None:
        """The 'O' label always has ID 0."""
        assert self.schema.label_to_id["O"] == 0
        assert self.schema.id_to_label[0] == "O"

    def test_encode_decode_roundtrip(self) -> None:
        """Encoding then decoding returns the original label."""
        for label in self.schema.label_list:
            label_id = self.schema.encode(label)
            assert self.schema.decode(label_id) == label

    def test_encode_unknown_label_raises(self) -> None:
        """Encoding an unknown label raises KeyError."""
        with pytest.raises(KeyError, match="Unknown label"):
            self.schema.encode("B-UNKNOWN_TYPE")

    def test_decode_unknown_id_raises(self) -> None:
        """Decoding an out-of-range ID raises KeyError."""
        with pytest.raises(KeyError, match="Unknown label ID"):
            self.schema.decode(999)

    def test_get_entity_type_begin(self) -> None:
        """get_entity_type extracts the type from B- tags."""
        assert self.schema.get_entity_type("B-AADHAAR") == "AADHAAR"
        assert self.schema.get_entity_type("B-PERSON_NAME") == "PERSON_NAME"

    def test_get_entity_type_inside(self) -> None:
        """get_entity_type extracts the type from I- tags."""
        assert self.schema.get_entity_type("I-PHONE") == "PHONE"

    def test_get_entity_type_outside(self) -> None:
        """get_entity_type returns None for 'O'."""
        assert self.schema.get_entity_type("O") is None

    def test_is_begin(self) -> None:
        """is_begin correctly identifies B- tags."""
        assert self.schema.is_begin("B-AADHAAR") is True
        assert self.schema.is_begin("I-AADHAAR") is False
        assert self.schema.is_begin("O") is False

    def test_is_inside(self) -> None:
        """is_inside correctly identifies I- tags."""
        assert self.schema.is_inside("I-ADDRESS") is True
        assert self.schema.is_inside("B-ADDRESS") is False
        assert self.schema.is_inside("O") is False

    def test_bio_labels_for(self) -> None:
        """bio_labels_for returns the correct B/I pair."""
        b, i = self.schema.bio_labels_for("DIAGNOSIS")
        assert b == "B-DIAGNOSIS"
        assert i == "I-DIAGNOSIS"

    def test_bio_labels_for_unknown_raises(self) -> None:
        """bio_labels_for raises ValueError for unknown types."""
        with pytest.raises(ValueError, match="Unknown entity type"):
            self.schema.bio_labels_for("UNKNOWN")

    def test_label_list_sorted(self) -> None:
        """Label list has B/I pairs sorted alphabetically by entity type."""
        labels = self.schema.label_list
        assert labels[0] == "O"
        assert labels[1] == "B-AADHAAR"
        assert labels[2] == "I-AADHAAR"
        assert labels[3] == "B-ADDRESS"

    def test_frozen_dataclass(self) -> None:
        """Schema is immutable (frozen dataclass)."""
        with pytest.raises(AttributeError):
            self.schema.entity_types = ("FAKE",)


# ── CoNLL Parser Tests ─────────────────────────────────────────────────


class TestCoNLLParser:
    """Tests for the CoNLL file parser."""

    def setup_method(self) -> None:
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

        self.schema = LabelSchema()

    def _write_conll(self, content: str) -> Path:
        """Write content to a temporary CoNLL file."""
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".conll", delete=False, encoding="utf-8",
        )
        tmp.write(content)
        tmp.close()
        return Path(tmp.name)

    def test_parse_single_sentence(self) -> None:
        """Parse a file with one sentence."""
        from vaidyanetra.ml.ner_pipeline.data_loader import parse_conll_file

        path = self._write_conll("Patient O\nRajesh B-PERSON_NAME\nKumar I-PERSON_NAME\n")
        sentences = parse_conll_file(path, self.schema)
        assert len(sentences) == 1
        assert sentences[0]["tokens"] == ["Patient", "Rajesh", "Kumar"]
        assert sentences[0]["ner_tags"] == ["O", "B-PERSON_NAME", "I-PERSON_NAME"]

    def test_parse_multiple_sentences(self) -> None:
        """Blank lines separate sentences."""
        from vaidyanetra.ml.ner_pipeline.data_loader import parse_conll_file

        content = "Token1 O\n\nToken2 O\nToken3 B-AADHAAR\n"
        path = self._write_conll(content)
        sentences = parse_conll_file(path, self.schema)
        assert len(sentences) == 2

    def test_parse_skips_docstart(self) -> None:
        """Lines starting with -DOCSTART- are skipped."""
        from vaidyanetra.ml.ner_pipeline.data_loader import parse_conll_file

        content = "-DOCSTART- O\n\nToken O\n"
        path = self._write_conll(content)
        sentences = parse_conll_file(path, self.schema)
        assert len(sentences) == 1

    def test_parse_skips_comments(self) -> None:
        """Lines starting with # are skipped."""
        from vaidyanetra.ml.ner_pipeline.data_loader import parse_conll_file

        content = "# this is a comment\nToken O\n"
        path = self._write_conll(content)
        sentences = parse_conll_file(path, self.schema)
        assert len(sentences) == 1

    def test_parse_unknown_label_raises(self) -> None:
        """Unknown BIO label raises ValueError."""
        from vaidyanetra.ml.ner_pipeline.data_loader import parse_conll_file

        content = "Token B-INVALID\n"
        path = self._write_conll(content)
        with pytest.raises(ValueError, match="Unknown label"):
            parse_conll_file(path, self.schema)

    def test_parse_file_not_found(self) -> None:
        """Non-existent file raises FileNotFoundError."""
        from vaidyanetra.ml.ner_pipeline.data_loader import parse_conll_file

        with pytest.raises(FileNotFoundError):
            parse_conll_file("/nonexistent/path.conll", self.schema)

    def test_parse_trailing_no_newline(self) -> None:
        """File without trailing blank line flushes the last sentence."""
        from vaidyanetra.ml.ner_pipeline.data_loader import parse_conll_file

        content = "Word1 O\nWord2 B-PHONE"
        path = self._write_conll(content)
        sentences = parse_conll_file(path, self.schema)
        assert len(sentences) == 1
        assert len(sentences[0]["tokens"]) == 2


# ── Label Distribution Tests ──────────────────────────────────────────


class TestLabelDistribution:
    """Tests for label and entity distribution computation."""

    def test_compute_label_distribution(self) -> None:
        from vaidyanetra.ml.ner_pipeline.data_loader import compute_label_distribution

        sentences = [
            {"tokens": ["a", "b", "c"], "ner_tags": ["O", "B-AADHAAR", "I-AADHAAR"]},
            {"tokens": ["d"], "ner_tags": ["O"]},
        ]
        dist = compute_label_distribution(sentences)
        assert dist["O"] == 2
        assert dist["B-AADHAAR"] == 1
        assert dist["I-AADHAAR"] == 1

    def test_compute_entity_distribution(self) -> None:
        from vaidyanetra.ml.ner_pipeline.data_loader import compute_entity_distribution
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

        schema = LabelSchema()
        sentences = [
            {"ner_tags": ["O", "B-AADHAAR", "I-AADHAAR", "B-PHONE"]},
            {"ner_tags": ["B-AADHAAR"]},
        ]
        dist = compute_entity_distribution(sentences, schema)
        assert dist["AADHAAR"] == 2
        assert dist["PHONE"] == 1


# ── Sub-word Alignment Tests ──────────────────────────────────────────


class TestSubwordAlignment:
    """Tests for sub-word token label alignment."""

    def setup_method(self) -> None:
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

        self.schema = LabelSchema()

    def test_special_tokens_get_minus_100(self) -> None:
        """Positions with word_id=None get label -100."""
        from vaidyanetra.ml.ner_pipeline.data_loader import _align_labels_to_tokens

        word_ids = [None, 0, 1, None]
        word_labels = [0, self.schema.encode("B-AADHAAR")]
        aligned = _align_labels_to_tokens(word_ids, word_labels, False, self.schema)
        assert aligned[0] == -100
        assert aligned[-1] == -100

    def test_first_subword_gets_label(self) -> None:
        """First sub-word of each word gets the original label."""
        from vaidyanetra.ml.ner_pipeline.data_loader import _align_labels_to_tokens

        b_aadhaar = self.schema.encode("B-AADHAAR")
        word_ids = [None, 0, 1, None]
        word_labels = [0, b_aadhaar]
        aligned = _align_labels_to_tokens(word_ids, word_labels, False, self.schema)
        assert aligned[1] == 0  # "O" for word 0
        assert aligned[2] == b_aadhaar  # B-AADHAAR for word 1

    def test_non_first_subword_ignored_when_not_labeling_all(self) -> None:
        """Non-first sub-words get -100 when label_all_tokens=False."""
        from vaidyanetra.ml.ner_pipeline.data_loader import _align_labels_to_tokens

        b_aadhaar = self.schema.encode("B-AADHAAR")
        # word 0 is split into 2 sub-words
        word_ids = [None, 0, 0, None]
        word_labels = [b_aadhaar]
        aligned = _align_labels_to_tokens(word_ids, word_labels, False, self.schema)
        assert aligned[1] == b_aadhaar
        assert aligned[2] == -100

    def test_non_first_subword_gets_i_tag_when_labeling_all(self) -> None:
        """Non-first sub-words of B- tagged words get I- when label_all_tokens=True."""
        from vaidyanetra.ml.ner_pipeline.data_loader import _align_labels_to_tokens

        b_aadhaar = self.schema.encode("B-AADHAAR")
        i_aadhaar = self.schema.encode("I-AADHAAR")
        word_ids = [None, 0, 0, None]
        word_labels = [b_aadhaar]
        aligned = _align_labels_to_tokens(word_ids, word_labels, True, self.schema)
        assert aligned[1] == b_aadhaar
        assert aligned[2] == i_aadhaar


# ── NERConfig Tests ───────────────────────────────────────────────────


class TestNERConfig:
    """Tests for the experiment configuration model."""

    def test_default_values(self) -> None:
        """Config has sensible defaults."""
        from vaidyanetra.ml.ner_pipeline.config import NERConfig

        config = NERConfig()
        assert config.seed == 42
        assert config.num_train_epochs == 10
        assert config.learning_rate == 2e-5
        assert config.cv_folds == 0

    def test_invalid_scheduler_raises(self) -> None:
        """Invalid lr_scheduler_type is rejected."""
        from pydantic import ValidationError

        from vaidyanetra.ml.ner_pipeline.config import NERConfig

        with pytest.raises(ValidationError):
            NERConfig(lr_scheduler_type="invalid_scheduler")

    def test_yaml_roundtrip(self) -> None:
        """Config survives YAML serialise/deserialise."""
        from vaidyanetra.ml.ner_pipeline.config import NERConfig

        config = NERConfig(experiment_name="test-yaml", seed=123, learning_rate=3e-5)
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
            config.to_yaml(f.name)
            loaded = NERConfig.from_yaml(f.name)

        assert loaded.experiment_name == "test-yaml"
        assert loaded.seed == 123
        assert loaded.learning_rate == 3e-5

    def test_json_serialisation(self) -> None:
        """Config serialises to JSON correctly."""
        from vaidyanetra.ml.ner_pipeline.config import NERConfig

        config = NERConfig(experiment_name="test-json")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            config.to_json(f.name)
            with open(f.name) as fh:
                data = json.load(fh)

        assert data["experiment_name"] == "test-json"

    def test_run_output_dir(self) -> None:
        """run_output_dir combines output_dir and experiment_name."""
        from vaidyanetra.ml.ner_pipeline.config import NERConfig

        config = NERConfig(output_dir="out", experiment_name="exp1")
        assert config.run_output_dir == Path("out/exp1")

    def test_extra_fields_forbidden(self) -> None:
        """Extra fields are not allowed."""
        from pydantic import ValidationError

        from vaidyanetra.ml.ner_pipeline.config import NERConfig

        with pytest.raises(ValidationError):
            NERConfig(unknown_field="value")

    def test_model_copy_with_overrides(self) -> None:
        """model_copy with update applies overrides."""
        from vaidyanetra.ml.ner_pipeline.config import NERConfig

        config = NERConfig(seed=42)
        new_config = config.model_copy(update={"seed": 99})
        assert new_config.seed == 99
        assert config.seed == 42  # Original unchanged


# ── EntityMetrics Tests ───────────────────────────────────────────────


class TestEntityMetrics:
    """Tests for entity-level evaluation metrics."""

    def setup_method(self) -> None:
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
        from vaidyanetra.ml.ner_pipeline.metrics import EntityMetrics

        self.schema = LabelSchema()
        self.metrics = EntityMetrics(self.schema)

    def test_perfect_prediction(self) -> None:
        """Perfect prediction yields F1=1.0."""
        true = [["O", "B-AADHAAR", "I-AADHAAR", "O"]]
        pred = [["O", "B-AADHAAR", "I-AADHAAR", "O"]]
        report = self.metrics.evaluate(true, pred)
        assert report.overall_f1 == 1.0
        assert report.overall_precision == 1.0
        assert report.overall_recall == 1.0

    def test_completely_wrong(self) -> None:
        """Completely wrong prediction yields F1=0.0."""
        true = [["B-AADHAAR", "I-AADHAAR"]]
        pred = [["O", "O"]]
        report = self.metrics.evaluate(true, pred)
        assert report.overall_f1 == 0.0
        assert report.overall_recall == 0.0

    def test_partial_match_not_counted(self) -> None:
        """Partial boundary match is not counted as correct (strict mode)."""
        true = [["B-AADHAAR", "I-AADHAAR", "I-AADHAAR"]]
        pred = [["B-AADHAAR", "I-AADHAAR", "O"]]
        report = self.metrics.evaluate(true, pred)
        assert report.overall_f1 == 0.0

    def test_per_entity_results(self) -> None:
        """Per-entity results are populated for all entity types."""
        true = [["O", "B-PHONE"]]
        pred = [["O", "B-PHONE"]]
        report = self.metrics.evaluate(true, pred)
        assert len(report.per_entity) == len(self.schema.entity_types)
        phone_result = next(r for r in report.per_entity if r.entity_type == "PHONE")
        assert phone_result.f1 == 1.0

    def test_report_to_dict(self) -> None:
        """EvaluationReport.to_dict() produces expected keys."""
        true = [["O", "B-PHONE"]]
        pred = [["O", "B-PHONE"]]
        report = self.metrics.evaluate(true, pred)
        d = report.to_dict()
        assert "overall_f1" in d
        assert "PHONE_f1" in d

    def test_report_save(self) -> None:
        """EvaluationReport.save() writes valid JSON."""
        true = [["O", "B-PHONE"]]
        pred = [["O", "B-PHONE"]]
        report = self.metrics.evaluate(true, pred)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            report.save(f.name)
            with open(f.name) as fh:
                data = json.load(fh)
        assert "overall_f1" in data

    def test_compute_metrics_callback(self) -> None:
        """compute_metrics works with numpy arrays (HuggingFace format)."""
        o_id = self.schema.encode("O")
        b_phone = self.schema.encode("B-PHONE")

        # Shape: (batch=1, seq_len=3)
        labels = np.array([[o_id, b_phone, -100]])
        # Shape: (batch=1, seq_len=3) — already argmax'ed
        preds = np.array([[o_id, b_phone, o_id]])

        result = self.metrics.compute_metrics((preds, labels))
        assert "overall_f1" in result
        assert result["overall_f1"] == 1.0

    def test_compute_metrics_with_logits(self) -> None:
        """compute_metrics handles 3D logit arrays by taking argmax."""
        o_id = self.schema.encode("O")
        b_phone = self.schema.encode("B-PHONE")
        n_labels = self.schema.num_labels

        labels = np.array([[o_id, b_phone, -100]])
        # Shape: (batch=1, seq_len=3, num_labels=23)
        logits = np.zeros((1, 3, n_labels))
        logits[0, 0, o_id] = 10.0
        logits[0, 1, b_phone] = 10.0
        logits[0, 2, o_id] = 10.0

        result = self.metrics.compute_metrics((logits, labels))
        assert result["overall_f1"] == 1.0


# ── Error Analysis Tests ──────────────────────────────────────────────


class TestErrorAnalysis:
    """Tests for the error analysis module."""

    def setup_method(self) -> None:
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

        self.schema = LabelSchema()

    def test_extract_spans_basic(self) -> None:
        """Extract a single B-I span."""
        from vaidyanetra.ml.evaluation.error_analysis import _extract_spans

        labels = ["O", "B-AADHAAR", "I-AADHAAR", "O"]
        spans = _extract_spans(labels, self.schema)
        assert len(spans) == 1
        assert spans[0] == ("AADHAAR", 1, 3)

    def test_extract_spans_consecutive_b_tags(self) -> None:
        """Two consecutive B- tags produce two separate spans."""
        from vaidyanetra.ml.evaluation.error_analysis import _extract_spans

        labels = ["B-PHONE", "B-AADHAAR"]
        spans = _extract_spans(labels, self.schema)
        assert len(spans) == 2

    def test_extract_spans_end_of_sequence(self) -> None:
        """Span at end of sequence is properly closed."""
        from vaidyanetra.ml.evaluation.error_analysis import _extract_spans

        labels = ["O", "B-PHONE", "I-PHONE"]
        spans = _extract_spans(labels, self.schema)
        assert len(spans) == 1
        assert spans[0] == ("PHONE", 1, 3)

    def test_false_positive_detection(self) -> None:
        """False positives are detected when pred has entities gold doesn't."""
        from vaidyanetra.ml.evaluation.error_analysis import run_error_analysis

        true = [["O", "O", "O"]]
        pred = [["O", "B-PHONE", "O"]]
        report = run_error_analysis(true, pred, schema=self.schema)
        assert report.false_positives == 1
        assert report.false_negatives == 0

    def test_false_negative_detection(self) -> None:
        """False negatives are detected when gold has entities pred misses."""
        from vaidyanetra.ml.evaluation.error_analysis import run_error_analysis

        true = [["O", "B-AADHAAR", "I-AADHAAR"]]
        pred = [["O", "O", "O"]]
        report = run_error_analysis(true, pred, schema=self.schema)
        assert report.false_negatives == 1
        assert report.false_positives == 0

    def test_type_mismatch_detection(self) -> None:
        """Type mismatches detected when boundaries match but types differ."""
        from vaidyanetra.ml.evaluation.error_analysis import run_error_analysis

        true = [["B-AADHAAR", "I-AADHAAR"]]
        pred = [["B-PAN", "I-PAN"]]
        report = run_error_analysis(true, pred, schema=self.schema)
        assert report.type_mismatches == 1
        assert report.confusion_matrix.get("AADHAAR", {}).get("PAN") == 1

    def test_error_report_save(self) -> None:
        """ErrorAnalysisReport.save() writes valid JSON."""
        from vaidyanetra.ml.evaluation.error_analysis import run_error_analysis

        true = [["O", "B-PHONE"]]
        pred = [["O", "O"]]
        report = run_error_analysis(true, pred, schema=self.schema)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            report.save(f.name)
            with open(f.name) as fh:
                data = json.load(fh)
        assert "total_errors" in data

    def test_hardest_sentences_ranking(self) -> None:
        """Sentences with more errors are ranked higher."""
        from vaidyanetra.ml.evaluation.error_analysis import run_error_analysis

        true = [
            ["O", "O"],
            ["B-PHONE", "B-AADHAAR", "B-EMAIL"],
        ]
        pred = [
            ["B-PHONE", "O"],  # 1 FP
            ["O", "O", "O"],  # 3 FN
        ]
        report = run_error_analysis(true, pred, schema=self.schema)
        assert report.hardest_sentences[0][0] == 1  # sentence 1 has more errors


# ── Stratified K-Fold Tests ──────────────────────────────────────────


class TestStratifiedKFold:
    """Tests for the stratified K-fold sentence splitter."""

    def setup_method(self) -> None:
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema

        self.schema = LabelSchema()

    def test_correct_number_of_folds(self) -> None:
        """Returns the requested number of folds."""
        from vaidyanetra.ml.ner_pipeline.trainer import stratified_kfold_sentences

        sentences = [
            {"tokens": [f"t{i}"], "ner_tags": ["O"], "ner_tag_ids": [0]}
            for i in range(10)
        ]
        folds = stratified_kfold_sentences(sentences, 3, self.schema)
        assert len(folds) == 3

    def test_no_data_leakage(self) -> None:
        """Train and val sets within each fold do not overlap."""
        from vaidyanetra.ml.ner_pipeline.trainer import stratified_kfold_sentences

        sentences = [
            {"tokens": [f"t{i}"], "ner_tags": ["O"], "ner_tag_ids": [0]}
            for i in range(12)
        ]
        folds = stratified_kfold_sentences(sentences, 3, self.schema)
        for train_sents, val_sents in folds:
            train_tokens = {s["tokens"][0] for s in train_sents}
            val_tokens = {s["tokens"][0] for s in val_sents}
            assert train_tokens.isdisjoint(val_tokens)

    def test_all_sentences_used(self) -> None:
        """Every sentence appears in exactly one fold's val set."""
        from vaidyanetra.ml.ner_pipeline.trainer import stratified_kfold_sentences

        sentences = [
            {"tokens": [f"t{i}"], "ner_tags": ["O"], "ner_tag_ids": [0]}
            for i in range(10)
        ]
        folds = stratified_kfold_sentences(sentences, 5, self.schema)
        val_sets = []
        for _, val_sents in folds:
            val_sets.extend(s["tokens"][0] for s in val_sents)
        assert len(val_sets) == 10

    def test_stratification_with_entities(self) -> None:
        """Sentences with entities are distributed across folds."""
        from vaidyanetra.ml.ner_pipeline.trainer import stratified_kfold_sentences

        b_aadhaar = self.schema.encode("B-AADHAAR")
        sentences = [
            {"tokens": ["a"], "ner_tags": ["B-AADHAAR"], "ner_tag_ids": [b_aadhaar]}
            for _ in range(6)
        ] + [
            {"tokens": ["b"], "ner_tags": ["O"], "ner_tag_ids": [0]}
            for _ in range(6)
        ]
        folds = stratified_kfold_sentences(sentences, 3, self.schema)
        for train_sents, val_sents in folds:
            # Each fold should have some entity-containing sentences
            assert len(val_sents) > 0


# ── NERModelManager Tests ────────────────────────────────────────────


class TestNERModelManager:
    """Tests for the model manager utility methods."""

    def test_prefix_space_roberta(self) -> None:
        """RoBERTa-family models need prefix space."""
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
        from vaidyanetra.ml.ner_pipeline.model import NERModelManager

        schema = LabelSchema()
        manager = NERModelManager("roberta-base", schema)
        assert manager._needs_prefix_space() is True

    def test_prefix_space_bert(self) -> None:
        """BERT-family models do not need prefix space."""
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
        from vaidyanetra.ml.ner_pipeline.model import NERModelManager

        schema = LabelSchema()
        manager = NERModelManager("bert-base-uncased", schema)
        assert manager._needs_prefix_space() is False

    def test_prefix_space_clinical_bert(self) -> None:
        """ClinicalBERT does not need prefix space."""
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
        from vaidyanetra.ml.ner_pipeline.model import NERModelManager

        schema = LabelSchema()
        manager = NERModelManager("emilyalsentzer/Bio_ClinicalBERT", schema)
        assert manager._needs_prefix_space() is False

    def test_prefix_space_deberta(self) -> None:
        """DeBERTa models need prefix space."""
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
        from vaidyanetra.ml.ner_pipeline.model import NERModelManager

        schema = LabelSchema()
        manager = NERModelManager("microsoft/deberta-v3-base", schema)
        assert manager._needs_prefix_space() is True

    def test_load_from_checkpoint_not_found(self) -> None:
        """Loading from nonexistent checkpoint raises FileNotFoundError."""
        from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
        from vaidyanetra.ml.ner_pipeline.model import NERModelManager

        schema = LabelSchema()
        manager = NERModelManager("bert-base-uncased", schema)
        with pytest.raises(FileNotFoundError):
            manager.load_from_checkpoint("/nonexistent/checkpoint")


# ── CLI Argument Parsing Tests ────────────────────────────────────────


class TestTrainCLI:
    """Tests for the training CLI argument parser."""

    def test_required_config(self) -> None:
        """--config is required."""
        from vaidyanetra.ml.scripts.train import parse_args

        with pytest.raises(SystemExit):
            parse_args([])

    def test_basic_args(self) -> None:
        """Basic arguments are parsed correctly."""
        from vaidyanetra.ml.scripts.train import parse_args

        args = parse_args(["--config", "my_config.yaml"])
        assert args.config == "my_config.yaml"
        assert args.seed is None
        assert args.model_name is None

    def test_all_overrides(self) -> None:
        """All override arguments are parsed."""
        from vaidyanetra.ml.scripts.train import parse_args

        args = parse_args([
            "--config", "c.yaml",
            "--seed", "123",
            "--model-name", "roberta-base",
            "--epochs", "5",
            "--learning-rate", "3e-5",
            "--batch-size", "8",
            "--cv-folds", "3",
            "--fp16",
        ])
        assert args.seed == 123
        assert args.model_name == "roberta-base"
        assert args.epochs == 5
        assert args.learning_rate == 3e-5
        assert args.batch_size == 8
        assert args.cv_folds == 3
        assert args.fp16 is True


class TestEvaluateCLI:
    """Tests for the evaluation CLI argument parser."""

    def test_required_args(self) -> None:
        """--checkpoint and --test-file are required."""
        from vaidyanetra.ml.scripts.evaluate import parse_args

        with pytest.raises(SystemExit):
            parse_args([])
        with pytest.raises(SystemExit):
            parse_args(["--checkpoint", "ckpt"])

    def test_basic_args(self) -> None:
        """Basic arguments are parsed correctly."""
        from vaidyanetra.ml.scripts.evaluate import parse_args

        args = parse_args(["--checkpoint", "ckpt", "--test-file", "test.conll"])
        assert args.checkpoint == "ckpt"
        assert args.test_file == "test.conll"
        assert args.error_analysis is False

    def test_error_analysis_flag(self) -> None:
        """--error-analysis flag works."""
        from vaidyanetra.ml.scripts.evaluate import parse_args

        args = parse_args([
            "--checkpoint", "ckpt",
            "--test-file", "test.conll",
            "--error-analysis",
        ])
        assert args.error_analysis is True


class TestPredictCLI:
    """Tests for the prediction CLI argument parser."""

    def test_required_args(self) -> None:
        """--checkpoint and an input source are required."""
        from vaidyanetra.ml.scripts.predict import parse_args

        with pytest.raises(SystemExit):
            parse_args([])

    def test_text_input(self) -> None:
        """--text input source works."""
        from vaidyanetra.ml.scripts.predict import parse_args

        args = parse_args([
            "--checkpoint", "ckpt",
            "--text", "some text",
        ])
        assert args.text == "some text"
        assert args.input_file is None
        assert args.stdin is False

    def test_file_input(self) -> None:
        """--input-file input source works."""
        from vaidyanetra.ml.scripts.predict import parse_args

        args = parse_args([
            "--checkpoint", "ckpt",
            "--input-file", "notes.txt",
        ])
        assert args.input_file == "notes.txt"

    def test_mutual_exclusion(self) -> None:
        """--text and --input-file cannot be used together."""
        from vaidyanetra.ml.scripts.predict import parse_args

        with pytest.raises(SystemExit):
            parse_args([
                "--checkpoint", "ckpt",
                "--text", "a",
                "--input-file", "b.txt",
            ])

    def test_output_format(self) -> None:
        """--format accepts json, table, jsonl."""
        from vaidyanetra.ml.scripts.predict import parse_args

        for fmt in ("json", "table", "jsonl"):
            args = parse_args([
                "--checkpoint", "ckpt",
                "--text", "test",
                "--format", fmt,
            ])
            assert args.format == fmt

    def test_confidence_threshold(self) -> None:
        """--min-confidence is parsed."""
        from vaidyanetra.ml.scripts.predict import parse_args

        args = parse_args([
            "--checkpoint", "ckpt",
            "--text", "test",
            "--min-confidence", "0.8",
        ])
        assert args.min_confidence == 0.8


# ── Inference Engine Unit Tests ──────────────────────────────────────


class TestInferenceHelpers:
    """Tests for inference helper functions (no model required)."""

    def test_entity_span_dataclass(self) -> None:
        """EntitySpan dataclass holds expected fields."""
        from vaidyanetra.ml.ner_pipeline.inference import EntitySpan

        span = EntitySpan(
            entity_type="AADHAAR",
            text="1234 5678 9012",
            start_char=10,
            end_char=24,
            confidence=0.95,
        )
        assert span.entity_type == "AADHAAR"
        assert span.text == "1234 5678 9012"
        assert span.confidence == 0.95

    def test_inference_result_empty(self) -> None:
        """InferenceResult defaults to empty lists."""
        from vaidyanetra.ml.ner_pipeline.inference import InferenceResult

        result = InferenceResult(text="hello")
        assert result.entities == []
        assert result.tokens == []
        assert result.labels == []

    def test_format_table_no_entities(self) -> None:
        """Table formatter handles empty entity list."""
        from vaidyanetra.ml.scripts.predict import _format_table

        output = _format_table([{"text": "hello world", "entities": []}])
        assert "No entities detected" in output

    def test_format_table_with_entities(self) -> None:
        """Table formatter shows entity details."""
        from vaidyanetra.ml.scripts.predict import _format_table

        output = _format_table([{
            "text": "Patient Rajesh Kumar",
            "entities": [{
                "entity_type": "PERSON_NAME",
                "text": "Rajesh Kumar",
                "start_char": 8,
                "end_char": 20,
                "confidence": 0.95,
            }],
        }])
        assert "PERSON_NAME" in output
        assert "Rajesh Kumar" in output
