"""
Unit tests for the enhanced VaidyaNetra Anonymiser service.

Covers:
    - Regex detection engine (structured PII patterns)
    - NER detection engine (entity type mapping, confidence threshold)
    - Hybrid detection engine (overlap resolution, confidence boosting)
    - Pseudonymisation engine (deterministic generation, referential consistency)
    - Document handler (PDF, DOCX, plain text extraction)
    - Anonymisation service (redaction mode, pseudonymisation mode)
    - Updated schemas (new entity types, modes, strategies)
    - Updated config (NER settings, validation)
"""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ═══════════════════════════════════════════════════════════════════════
# Regex detection engine
# ═══════════════════════════════════════════════════════════════════════


class TestRegexEngine:
    """Tests for the regex-based PII detection engine."""

    def test_detect_aadhaar_spaced(self) -> None:
        """Detect Aadhaar numbers with space separators."""
        from vaidyanetra.services.anonymiser.services.regex_engine import (
            detect_with_regex,
        )

        text = "Aadhaar: 2345 6789 0123"
        entities = detect_with_regex(text)
        aadhaar = [e for e in entities if e.entity_type == "AADHAAR"]
        assert len(aadhaar) == 1
        assert aadhaar[0].text == "2345 6789 0123"
        assert aadhaar[0].confidence == 0.95
        assert aadhaar[0].source == "regex"

    def test_detect_aadhaar_contiguous(self) -> None:
        """Detect Aadhaar numbers without separators."""
        from vaidyanetra.services.anonymiser.services.regex_engine import (
            detect_with_regex,
        )

        text = "ID: 234567890123"
        entities = detect_with_regex(text)
        aadhaar = [e for e in entities if e.entity_type == "AADHAAR"]
        assert len(aadhaar) == 1

    def test_detect_pan(self) -> None:
        """Detect PAN numbers."""
        from vaidyanetra.services.anonymiser.services.regex_engine import (
            detect_with_regex,
        )

        text = "PAN: ABCPD1234E"
        entities = detect_with_regex(text)
        pan = [e for e in entities if e.entity_type == "PAN"]
        assert len(pan) == 1
        assert pan[0].text == "ABCPD1234E"
        assert pan[0].confidence == 0.98

    def test_detect_phone_with_country_code(self) -> None:
        """Detect phone numbers with +91 prefix."""
        from vaidyanetra.services.anonymiser.services.regex_engine import (
            detect_with_regex,
        )

        text = "Call +91 98765 43210"
        entities = detect_with_regex(text)
        phone = [e for e in entities if e.entity_type == "PHONE"]
        assert len(phone) == 1

    def test_detect_email(self) -> None:
        """Detect email addresses."""
        from vaidyanetra.services.anonymiser.services.regex_engine import (
            detect_with_regex,
        )

        text = "Email: dr.kumar@hospital.org"
        entities = detect_with_regex(text)
        email = [e for e in entities if e.entity_type == "EMAIL"]
        assert len(email) == 1
        assert email[0].text == "dr.kumar@hospital.org"
        assert email[0].confidence == 0.99

    def test_detect_name_with_honorific(self) -> None:
        """Detect names preceded by Indian honorifics."""
        from vaidyanetra.services.anonymiser.services.regex_engine import (
            detect_with_regex,
        )

        text = "Patient Dr. Rajesh Kumar admitted today."
        entities = detect_with_regex(text)
        names = [e for e in entities if e.entity_type == "NAME"]
        assert len(names) == 1
        assert "Rajesh Kumar" in names[0].text

    def test_detect_dob(self) -> None:
        """Detect dates of birth."""
        from vaidyanetra.services.anonymiser.services.regex_engine import (
            detect_with_regex,
        )

        text = "Born on 15-03-1985 in Delhi."
        entities = detect_with_regex(text)
        dob = [e for e in entities if e.entity_type == "DOB"]
        assert len(dob) == 1
        assert dob[0].text == "15-03-1985"

    def test_filter_by_entity_types(self) -> None:
        """Only detect specified entity types."""
        from vaidyanetra.services.anonymiser.services.regex_engine import (
            detect_with_regex,
        )

        text = "Aadhaar 2345 6789 0123, PAN ABCPD1234E, email test@mail.com"
        entities = detect_with_regex(text, entity_types={"AADHAAR"})
        assert all(e.entity_type == "AADHAAR" for e in entities)

    def test_no_pii_returns_empty(self) -> None:
        """Clean text returns no entities."""
        from vaidyanetra.services.anonymiser.services.regex_engine import (
            detect_with_regex,
        )

        text = "The patient presented with fever and headache."
        entities = detect_with_regex(text)
        assert len(entities) == 0

    def test_multiple_pii_types(self) -> None:
        """Detect multiple PII types in a single text."""
        from vaidyanetra.services.anonymiser.services.regex_engine import (
            detect_with_regex,
        )

        text = (
            "Mr. Rajesh Kumar, Aadhaar 2345 6789 0123, "
            "PAN ABCPD1234E, phone +91 98765 43210, "
            "email rajesh@hospital.org, DOB 15-03-1985"
        )
        entities = detect_with_regex(text)
        types_found = {e.entity_type for e in entities}
        assert "AADHAAR" in types_found
        assert "PAN" in types_found
        assert "PHONE" in types_found
        assert "EMAIL" in types_found
        assert "NAME" in types_found
        assert "DOB" in types_found


# ═══════════════════════════════════════════════════════════════════════
# NER detection engine
# ═══════════════════════════════════════════════════════════════════════


class TestNEREngine:
    """Tests for the NER detection engine (mocked)."""

    def test_entity_type_mapping(self) -> None:
        """ML label types map correctly to service types."""
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            _ML_TO_SERVICE_TYPE,
        )

        assert _ML_TO_SERVICE_TYPE["PERSON_NAME"] == "NAME"
        assert _ML_TO_SERVICE_TYPE["AADHAAR"] == "AADHAAR"
        assert _ML_TO_SERVICE_TYPE["DIAGNOSIS"] == "DIAGNOSIS"

    def test_detected_entity_dataclass(self) -> None:
        """DetectedEntity holds expected attributes."""
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            DetectedEntity,
        )

        entity = DetectedEntity(
            entity_type="AADHAAR",
            text="1234 5678 9012",
            start=10,
            end=24,
            confidence=0.95,
            source="regex",
        )
        assert entity.entity_type == "AADHAAR"
        assert entity.start == 10
        assert entity.end == 24
        assert entity.confidence == 0.95

    def test_engine_not_loaded_raises(self) -> None:
        """Calling detect on an unloaded engine raises RuntimeError."""
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            NERDetectionEngine,
        )

        engine = NERDetectionEngine("/nonexistent/path")
        with pytest.raises(RuntimeError, match="not loaded"):
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                engine.detect("test text")
            )

    def test_is_loaded_false_by_default(self) -> None:
        """New engine reports is_loaded=False."""
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            NERDetectionEngine,
        )

        engine = NERDetectionEngine("/some/path")
        assert engine.is_loaded is False

    def test_load_nonexistent_checkpoint_raises(self) -> None:
        """Loading from nonexistent path raises FileNotFoundError."""
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            NERDetectionEngine,
        )

        engine = NERDetectionEngine("/nonexistent/checkpoint")
        with pytest.raises(FileNotFoundError):
            engine.load()


# ═══════════════════════════════════════════════════════════════════════
# Hybrid detection engine
# ═══════════════════════════════════════════════════════════════════════


class TestHybridEngine:
    """Tests for the hybrid regex + NER detection engine."""

    def test_spans_overlap(self) -> None:
        """Overlap detection works correctly."""
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            _spans_overlap,
        )
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            DetectedEntity,
        )

        a = DetectedEntity("A", "x", start=0, end=10)
        b = DetectedEntity("B", "y", start=5, end=15)
        c = DetectedEntity("C", "z", start=10, end=20)

        assert _spans_overlap(a, b) is True
        assert _spans_overlap(a, c) is False

    def test_overlap_ratio(self) -> None:
        """Overlap ratio computation is correct."""
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            _compute_overlap_ratio,
        )
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            DetectedEntity,
        )

        a = DetectedEntity("A", "x", start=0, end=10)
        b = DetectedEntity("B", "y", start=0, end=10)
        assert _compute_overlap_ratio(a, b) == 1.0

        c = DetectedEntity("C", "z", start=5, end=15)
        ratio = _compute_overlap_ratio(a, c)
        assert 0.3 < ratio < 0.4  # 5/15

    def test_merge_no_overlap(self) -> None:
        """Non-overlapping entities from both engines are kept."""
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            _merge_entities,
        )
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            DetectedEntity,
        )

        regex = [DetectedEntity("AADHAAR", "123", start=0, end=3, confidence=0.95, source="regex")]
        ner = [DetectedEntity("NAME", "Rajesh", start=10, end=16, confidence=0.88, source="ner")]

        merged, boosted = _merge_entities(regex, ner)
        assert len(merged) == 2
        assert boosted == 0

    def test_merge_overlap_same_type_boosts(self) -> None:
        """Overlapping entities of same type get confidence boost."""
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            _merge_entities,
        )
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            DetectedEntity,
        )

        regex = [DetectedEntity("AADHAAR", "2345 6789 0123", start=0, end=14, confidence=0.95, source="regex")]
        ner = [DetectedEntity("AADHAAR", "2345 6789 0123", start=0, end=14, confidence=0.92, source="ner")]

        merged, boosted = _merge_entities(regex, ner)
        assert len(merged) == 1
        assert merged[0].confidence == 1.0  # min(1.0, 0.95 + 0.05)
        assert merged[0].source == "hybrid"
        assert boosted == 1

    def test_merge_overlap_different_type_keeps_higher(self) -> None:
        """Overlapping entities of different types keep higher confidence."""
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            _merge_entities,
        )
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            DetectedEntity,
        )

        regex = [DetectedEntity("PAN", "ABCPD1234E", start=0, end=10, confidence=0.98, source="regex")]
        ner = [DetectedEntity("HOSPITAL_ID", "ABCPD1234E", start=0, end=10, confidence=0.60, source="ner")]

        merged, boosted = _merge_entities(regex, ner)
        assert len(merged) == 1
        assert merged[0].entity_type == "PAN"

    @pytest.mark.asyncio
    async def test_hybrid_regex_only(self) -> None:
        """Hybrid engine in regex-only mode skips NER."""
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            HybridDetectionEngine,
        )

        engine = HybridDetectionEngine(ner_engine=None)
        assert engine.has_ner is False

        result = await engine.detect(
            "Aadhaar 2345 6789 0123",
            use_regex=True,
            use_ner=True,  # NER is None, so ignored
        )
        assert result.regex_count >= 1
        assert result.ner_count == 0

    @pytest.mark.asyncio
    async def test_hybrid_detection_time(self) -> None:
        """Detection result reports wall-clock time."""
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            HybridDetectionEngine,
        )

        engine = HybridDetectionEngine(ner_engine=None)
        result = await engine.detect("Test text with ABCPD1234E PAN number")
        assert result.detection_time_ms > 0


# ═══════════════════════════════════════════════════════════════════════
# Pseudonymisation engine
# ═══════════════════════════════════════════════════════════════════════


class TestPseudonymiser:
    """Tests for the pseudonymisation engine."""

    def test_deterministic_generation(self) -> None:
        """Same input + salt always produces the same pseudonym."""
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            generate_pseudonym,
        )

        p1 = generate_pseudonym("NAME", "Rajesh Kumar", "salt123")
        p2 = generate_pseudonym("NAME", "Rajesh Kumar", "salt123")
        assert p1 == p2

    def test_different_salt_produces_different_pseudonym(self) -> None:
        """Different salts produce different pseudonyms."""
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            generate_pseudonym,
        )

        p1 = generate_pseudonym("NAME", "Rajesh Kumar", "salt1")
        p2 = generate_pseudonym("NAME", "Rajesh Kumar", "salt2")
        assert p1 != p2

    def test_pseudo_aadhaar_format_spaces(self) -> None:
        """Pseudonymised Aadhaar preserves space formatting."""
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            generate_pseudonym,
        )

        result = generate_pseudonym("AADHAAR", "2345 6789 0123", "salt")
        parts = result.split(" ")
        assert len(parts) == 3
        assert all(len(p) == 4 for p in parts)

    def test_pseudo_aadhaar_format_hyphens(self) -> None:
        """Pseudonymised Aadhaar preserves hyphen formatting."""
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            generate_pseudonym,
        )

        result = generate_pseudonym("AADHAAR", "2345-6789-0123", "salt")
        parts = result.split("-")
        assert len(parts) == 3

    def test_pseudo_pan_format(self) -> None:
        """Pseudonymised PAN has correct format (5 letters + 4 digits + 1 letter)."""
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            generate_pseudonym,
        )

        result = generate_pseudonym("PAN", "ABCPD1234E", "salt")
        assert len(result) == 10
        assert result[:5].isalpha() and result[:5].isupper()
        assert result[5:9].isdigit()
        assert result[9].isalpha() and result[9].isupper()

    def test_pseudo_email_format(self) -> None:
        """Pseudonymised email has valid format."""
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            generate_pseudonym,
        )

        result = generate_pseudonym("EMAIL", "test@hospital.org", "salt")
        assert "@" in result
        assert "." in result.split("@")[1]

    def test_pseudo_phone_with_country_code(self) -> None:
        """Pseudonymised phone preserves +91 prefix."""
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            generate_pseudonym,
        )

        result = generate_pseudonym("PHONE", "+91 98765 43210", "salt")
        assert result.startswith("+91")

    def test_pseudo_name_preserves_honorific(self) -> None:
        """Pseudonymised name preserves honorific prefix."""
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            generate_pseudonym,
        )

        result = generate_pseudonym("NAME", "Dr. Rajesh Kumar", "salt")
        assert result.startswith("Dr.")

    def test_unknown_type_returns_bracket_token(self) -> None:
        """Unknown entity type falls back to bracket token."""
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            generate_pseudonym,
        )

        result = generate_pseudonym("UNKNOWN_TYPE", "value", "salt")
        assert result == "[UNKNOWN_TYPE]"

    def test_pseudonymise_entities_referential_consistency(self) -> None:
        """Same entity text gets same pseudonym within a request."""
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            DetectedEntity,
        )
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            pseudonymise_entities,
        )

        entities = [
            DetectedEntity("NAME", "Rajesh", start=0, end=6, confidence=0.9),
            DetectedEntity("NAME", "Rajesh", start=50, end=56, confidence=0.9),
        ]
        text = "Rajesh went to the hospital. The doctor examined Rajesh."
        result = pseudonymise_entities(text, entities, "salt123")

        # Both occurrences should get the same pseudonym
        assert result.mappings[0].pseudonym == result.mappings[1].pseudonym

    def test_pseudonymise_entities_replaces_text(self) -> None:
        """Entities are actually replaced in the output text."""
        from vaidyanetra.services.anonymiser.services.ner_engine import (
            DetectedEntity,
        )
        from vaidyanetra.services.anonymiser.services.pseudonymiser import (
            pseudonymise_entities,
        )

        entities = [
            DetectedEntity("EMAIL", "test@mail.com", start=7, end=20, confidence=0.99),
        ]
        text = "Email: test@mail.com"
        result = pseudonymise_entities(text, entities, "salt")

        assert "test@mail.com" not in result.pseudonymised_text
        assert len(result.mappings) == 1
        assert result.mappings[0].original == "test@mail.com"


# ═══════════════════════════════════════════════════════════════════════
# Document handler
# ═══════════════════════════════════════════════════════════════════════


class TestDocumentHandler:
    """Tests for document text extraction."""

    def test_extract_plain_text(self) -> None:
        """UTF-8 plain text extraction."""
        from vaidyanetra.services.anonymiser.services.document_handler import (
            extract_text,
        )

        text = "Hello world"
        result = extract_text(text.encode("utf-8"), "text/plain")
        assert result == "Hello world"

    def test_extract_plain_text_fallback_latin1(self) -> None:
        """Latin-1 fallback for non-UTF-8 text."""
        from vaidyanetra.services.anonymiser.services.document_handler import (
            extract_text,
        )

        data = "Café résumé".encode("latin-1")
        result = extract_text(data, "text/plain")
        assert "Caf" in result

    def test_extract_csv(self) -> None:
        """CSV files are treated as plain text."""
        from vaidyanetra.services.anonymiser.services.document_handler import (
            extract_text,
        )

        csv_data = "name,age\nRajesh,45\n".encode("utf-8")
        result = extract_text(csv_data, "text/csv")
        assert "Rajesh" in result

    def test_unsupported_content_type(self) -> None:
        """Unsupported MIME type raises ValueError."""
        from vaidyanetra.services.anonymiser.services.document_handler import (
            extract_text,
        )

        with pytest.raises(ValueError, match="Unsupported content type"):
            extract_text(b"data", "application/xml")

    def test_detect_content_type_pdf(self) -> None:
        """Filename-based detection for PDF."""
        from vaidyanetra.services.anonymiser.services.document_handler import (
            detect_content_type,
        )

        assert detect_content_type("report.pdf") == "application/pdf"

    def test_detect_content_type_docx(self) -> None:
        """Filename-based detection for DOCX."""
        from vaidyanetra.services.anonymiser.services.document_handler import (
            detect_content_type,
        )

        mime = detect_content_type("report.docx")
        assert "wordprocessingml" in mime

    def test_detect_content_type_txt(self) -> None:
        """Filename-based detection for TXT."""
        from vaidyanetra.services.anonymiser.services.document_handler import (
            detect_content_type,
        )

        assert detect_content_type("notes.txt") == "text/plain"

    def test_detect_content_type_unknown(self) -> None:
        """Unknown extension returns None."""
        from vaidyanetra.services.anonymiser.services.document_handler import (
            detect_content_type,
        )

        assert detect_content_type("data.xyz") is None

    def test_all_supported_mimes(self) -> None:
        """ALL_SUPPORTED_MIMES contains expected types."""
        from vaidyanetra.services.anonymiser.services.document_handler import (
            ALL_SUPPORTED_MIMES,
        )

        assert "application/pdf" in ALL_SUPPORTED_MIMES
        assert "text/plain" in ALL_SUPPORTED_MIMES
        assert "text/csv" in ALL_SUPPORTED_MIMES
        assert any("wordprocessingml" in m for m in ALL_SUPPORTED_MIMES)


# ═══════════════════════════════════════════════════════════════════════
# Anonymisation service
# ═══════════════════════════════════════════════════════════════════════


class TestAnonymisationService:
    """Tests for the high-level anonymisation service."""

    @pytest.mark.asyncio
    async def test_redact_mode(self) -> None:
        """Redact mode replaces entities with bracket tokens."""
        from vaidyanetra.services.anonymiser.schemas import (
            AnonymisationMode,
            DetectionStrategy,
        )
        from vaidyanetra.services.anonymiser.services.anonymisation_service import (
            AnonymisationService,
        )
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            HybridDetectionEngine,
        )

        engine = HybridDetectionEngine(ner_engine=None)
        service = AnonymisationService(engine)

        result = await service.anonymise(
            "PAN: ABCPD1234E",
            mode=AnonymisationMode.REDACT,
            strategy=DetectionStrategy.REGEX_ONLY,
        )
        assert "[PAN]" in result.anonymised_text
        assert "ABCPD1234E" not in result.anonymised_text
        assert result.report.total_redactions >= 1
        assert result.report.mode == "redact"

    @pytest.mark.asyncio
    async def test_pseudonymise_mode(self) -> None:
        """Pseudonymise mode replaces entities with synthetic values."""
        from vaidyanetra.services.anonymiser.schemas import (
            AnonymisationMode,
            DetectionStrategy,
        )
        from vaidyanetra.services.anonymiser.services.anonymisation_service import (
            AnonymisationService,
        )
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            HybridDetectionEngine,
        )

        engine = HybridDetectionEngine(ner_engine=None)
        service = AnonymisationService(engine)

        result = await service.anonymise(
            "PAN: ABCPD1234E",
            mode=AnonymisationMode.PSEUDONYMISE,
            strategy=DetectionStrategy.REGEX_ONLY,
        )
        # Should not contain original PAN
        assert "ABCPD1234E" not in result.anonymised_text
        # Should not contain bracket token either (pseudonymised)
        assert "[PAN]" not in result.anonymised_text
        assert result.report.mode == "pseudonymise"

    @pytest.mark.asyncio
    async def test_report_contains_metadata(self) -> None:
        """Report includes detection source and strategy metadata."""
        from vaidyanetra.services.anonymiser.schemas import (
            AnonymisationMode,
            DetectionStrategy,
        )
        from vaidyanetra.services.anonymiser.services.anonymisation_service import (
            AnonymisationService,
        )
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            HybridDetectionEngine,
        )

        engine = HybridDetectionEngine(ner_engine=None)
        service = AnonymisationService(engine)

        result = await service.anonymise(
            "Email: dr.kumar@hospital.org",
            mode=AnonymisationMode.REDACT,
            strategy=DetectionStrategy.REGEX_ONLY,
            include_report=True,
        )
        assert result.report.detection_strategy == "regex_only"
        assert result.report.regex_detections >= 1
        assert len(result.report.entries) >= 1

        entry = result.report.entries[0]
        assert entry.detection_source == "regex"
        assert entry.confidence > 0.0

    @pytest.mark.asyncio
    async def test_no_report_when_excluded(self) -> None:
        """Entries list is empty when include_report=False."""
        from vaidyanetra.services.anonymiser.schemas import (
            AnonymisationMode,
            DetectionStrategy,
        )
        from vaidyanetra.services.anonymiser.services.anonymisation_service import (
            AnonymisationService,
        )
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            HybridDetectionEngine,
        )

        engine = HybridDetectionEngine(ner_engine=None)
        service = AnonymisationService(engine)

        result = await service.anonymise(
            "PAN: ABCPD1234E",
            include_report=False,
        )
        assert result.report.entries == []
        assert result.report.total_redactions >= 1

    @pytest.mark.asyncio
    async def test_filter_by_redaction_types(self) -> None:
        """Only specified redaction types are detected."""
        from vaidyanetra.services.anonymiser.schemas import (
            AnonymisationMode,
            DetectionStrategy,
            RedactionType,
        )
        from vaidyanetra.services.anonymiser.services.anonymisation_service import (
            AnonymisationService,
        )
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            HybridDetectionEngine,
        )

        engine = HybridDetectionEngine(ner_engine=None)
        service = AnonymisationService(engine)

        text = "PAN ABCPD1234E, email test@mail.com"
        result = await service.anonymise(
            text,
            redaction_types=[RedactionType.EMAIL],
            strategy=DetectionStrategy.REGEX_ONLY,
        )
        # PAN should remain untouched
        assert "ABCPD1234E" in result.anonymised_text
        # Email should be redacted
        assert "test@mail.com" not in result.anonymised_text

    @pytest.mark.asyncio
    async def test_empty_text_returns_no_redactions(self) -> None:
        """Text with no PII returns zero redactions."""
        from vaidyanetra.services.anonymiser.services.anonymisation_service import (
            AnonymisationService,
        )
        from vaidyanetra.services.anonymiser.services.hybrid_engine import (
            HybridDetectionEngine,
        )

        engine = HybridDetectionEngine(ner_engine=None)
        service = AnonymisationService(engine)

        result = await service.anonymise(
            "The patient has a mild fever."
        )
        assert result.anonymised_text == "The patient has a mild fever."
        assert result.report.total_redactions == 0


# ═══════════════════════════════════════════════════════════════════════
# Updated schemas
# ═══════════════════════════════════════════════════════════════════════


class TestSchemas:
    """Tests for updated Pydantic schemas."""

    def test_redaction_type_includes_clinical(self) -> None:
        """RedactionType enum includes clinical entity types."""
        from vaidyanetra.services.anonymiser.schemas import RedactionType

        assert RedactionType.DIAGNOSIS.value == "DIAGNOSIS"
        assert RedactionType.MEDICATION.value == "MEDICATION"
        assert RedactionType.PROCEDURE.value == "PROCEDURE"
        assert RedactionType.HOSPITAL_ID.value == "HOSPITAL_ID"

    def test_anonymisation_mode_enum(self) -> None:
        """AnonymisationMode enum has expected values."""
        from vaidyanetra.services.anonymiser.schemas import AnonymisationMode

        assert AnonymisationMode.REDACT.value == "redact"
        assert AnonymisationMode.PSEUDONYMISE.value == "pseudonymise"

    def test_detection_strategy_enum(self) -> None:
        """DetectionStrategy enum has expected values."""
        from vaidyanetra.services.anonymiser.schemas import DetectionStrategy

        assert DetectionStrategy.HYBRID.value == "hybrid"
        assert DetectionStrategy.REGEX_ONLY.value == "regex_only"
        assert DetectionStrategy.NER_ONLY.value == "ner_only"

    def test_redaction_entry_detection_source(self) -> None:
        """RedactionEntry includes detection_source field."""
        from vaidyanetra.services.anonymiser.schemas import (
            RedactionEntry,
            RedactionType,
        )

        entry = RedactionEntry(
            redaction_type=RedactionType.AADHAAR,
            original_value="2345 6789 0123",
            replacement="[AADHAAR]",
            start_position=0,
            end_position=14,
            confidence=0.95,
            detection_source="regex",
        )
        assert entry.detection_source == "regex"

    def test_redaction_report_strategy_fields(self) -> None:
        """RedactionReport includes strategy and engine count fields."""
        from vaidyanetra.services.anonymiser.schemas import RedactionReport

        report = RedactionReport(
            total_redactions=5,
            detection_strategy="hybrid",
            mode="redact",
            regex_detections=3,
            ner_detections=4,
            boosted_detections=2,
        )
        assert report.detection_strategy == "hybrid"
        assert report.regex_detections == 3
        assert report.ner_detections == 4
        assert report.boosted_detections == 2

    def test_anonymise_text_request_mode(self) -> None:
        """AnonymiseTextRequest includes mode and strategy."""
        from vaidyanetra.services.anonymiser.schemas import (
            AnonymisationMode,
            AnonymiseTextRequest,
            DetectionStrategy,
        )

        req = AnonymiseTextRequest(
            text="Test text",
            mode=AnonymisationMode.PSEUDONYMISE,
            strategy=DetectionStrategy.NER_ONLY,
        )
        assert req.mode == AnonymisationMode.PSEUDONYMISE
        assert req.strategy == DetectionStrategy.NER_ONLY

    def test_anonymise_text_request_defaults(self) -> None:
        """AnonymiseTextRequest has sensible defaults."""
        from vaidyanetra.services.anonymiser.schemas import (
            AnonymisationMode,
            AnonymiseTextRequest,
            DetectionStrategy,
        )

        req = AnonymiseTextRequest(text="Test")
        assert req.mode == AnonymisationMode.REDACT
        assert req.strategy == DetectionStrategy.HYBRID
        assert req.include_report is True
        assert req.redaction_types is None


# ═══════════════════════════════════════════════════════════════════════
# Updated config
# ═══════════════════════════════════════════════════════════════════════


class TestAnonymiserConfig:
    """Tests for anonymiser-specific configuration."""

    def test_ner_defaults(self) -> None:
        """NER settings have sensible defaults."""
        from vaidyanetra.services.anonymiser.config import AnonymiserSettings

        settings = AnonymiserSettings()
        assert settings.ANONYMISER_NER_ENABLED is False
        assert settings.ANONYMISER_NER_DEVICE == "cpu"
        assert settings.ANONYMISER_NER_MIN_CONFIDENCE == 0.5

    def test_supported_formats_includes_docx(self) -> None:
        """DOCX is now in the default supported formats."""
        from vaidyanetra.services.anonymiser.config import AnonymiserSettings

        settings = AnonymiserSettings()
        formats = settings.supported_format_list
        assert any("wordprocessingml" in f for f in formats)
        assert "application/pdf" in formats
        assert "text/plain" in formats

    def test_invalid_mode_raises(self) -> None:
        """Invalid default mode raises validation error."""
        from pydantic import ValidationError

        from vaidyanetra.services.anonymiser.config import AnonymiserSettings

        with pytest.raises(ValidationError):
            AnonymiserSettings(ANONYMISER_DEFAULT_MODE="invalid")

    def test_invalid_strategy_raises(self) -> None:
        """Invalid default strategy raises validation error."""
        from pydantic import ValidationError

        from vaidyanetra.services.anonymiser.config import AnonymiserSettings

        with pytest.raises(ValidationError):
            AnonymiserSettings(ANONYMISER_DEFAULT_STRATEGY="invalid")

    def test_max_file_size_bytes(self) -> None:
        """max_file_size_bytes correctly converts MB to bytes."""
        from vaidyanetra.services.anonymiser.config import AnonymiserSettings

        settings = AnonymiserSettings(ANONYMISER_MAX_FILE_SIZE_MB=10)
        assert settings.max_file_size_bytes == 10 * 1024 * 1024
