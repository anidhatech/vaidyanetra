"""
XGBoost-based structured validation scorer with SHAP explainability.

Computes an overall completeness/quality score for a regulatory
submission by extracting document features and running them through
an XGBoost model. Provides SHAP feature importance explanations for
transparency and audit compliance.

When no pre-trained XGBoost model is available, a built-in heuristic
model is trained on-the-fly using the feature vector and domain
knowledge priors.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from vaidyanetra.common.utils.logging import get_logger
from vaidyanetra.services.validator.schemas import (
    SHAPExplanation,
    ValidationScoreResult,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Feature names (order matters for XGBoost)
# ---------------------------------------------------------------------------

FEATURE_NAMES: list[str] = [
    "has_patient_name",
    "has_patient_age",
    "has_patient_gender",
    "has_reporter_name",
    "has_facility",
    "has_report_date",
    "has_adverse_event",
    "has_onset_date",
    "has_outcome",
    "has_severity",
    "has_suspect_drug",
    "has_dosage",
    "has_diagnosis",
    "has_consent",
    "has_causality",
    "has_batch_number",
    "has_medical_history",
    "has_indication",
    "num_sections_present",
    "text_length_chars",
    "num_dates_found",
    "num_drug_mentions",
    "has_digital_signature",
    "completeness_ratio",
]


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

# Regex patterns for feature extraction
_DATE_RE = re.compile(
    r"\b(?:\d{2}[/\-]\d{2}[/\-]\d{4}|\d{4}[\-/]\d{2}[\-/]\d{2})\b"
)
_DRUG_RE = re.compile(
    r"\b(?:Tab(?:let)?|Cap(?:sule)?|Inj(?:ection)?|Syp|Syr(?:up)?|"
    r"Oint(?:ment)?|Drops|Cream|Gel|Susp(?:ension)?)\b",
    re.IGNORECASE,
)

_FIELD_PATTERNS: dict[str, list[str]] = {
    "has_patient_name": ["patient name", "name of patient", "patient's name"],
    "has_patient_age": ["age", "patient age", "dob", "date of birth"],
    "has_patient_gender": ["gender", "sex", "male", "female"],
    "has_reporter_name": ["reporter", "reported by", "investigator", "physician"],
    "has_facility": ["hospital", "facility", "institution", "clinical site", "centre"],
    "has_report_date": ["date of report", "report date", "reporting date"],
    "has_adverse_event": [
        "adverse event", "adverse reaction", "ae description",
        "sae", "adverse experience",
    ],
    "has_onset_date": ["onset date", "date of onset", "event date"],
    "has_outcome": [
        "outcome", "recovered", "not recovered", "fatal",
        "recovering", "event outcome",
    ],
    "has_severity": [
        "severity", "seriousness", "serious", "non-serious",
        "seriousness criteria",
    ],
    "has_suspect_drug": [
        "suspect drug", "suspect product", "drug name",
        "medication", "investigational product",
    ],
    "has_dosage": ["dosage", "dose", "mg", "mcg", "ml", "posology"],
    "has_diagnosis": ["diagnosis", "clinical diagnosis", "primary diagnosis"],
    "has_consent": [
        "consent", "informed consent", "patient consent", "written consent",
    ],
    "has_causality": [
        "causality", "causal relationship", "naranjo", "who-umc",
    ],
    "has_batch_number": ["batch no", "batch number", "lot number", "lot no"],
    "has_medical_history": [
        "medical history", "relevant history", "past medical history",
    ],
    "has_indication": ["indication", "reason for use", "therapeutic indication"],
    "has_digital_signature": [
        "digital signature", "digitally signed", "e-signature",
        "electronic signature",
    ],
}


def extract_features(
    text: str,
    completeness_ratio: float = 0.0,
) -> dict[str, float]:
    """
    Extract the feature vector from submission text.

    Returns a dict mapping feature names to float values (0.0/1.0 for
    boolean features, counts for numeric features).
    """
    text_lower = text.lower()
    features: dict[str, float] = {}

    # Boolean field-presence features
    for feature_name, patterns in _FIELD_PATTERNS.items():
        found = any(p in text_lower for p in patterns)
        features[feature_name] = 1.0 if found else 0.0

    # Count-based features
    sections_present = sum(
        1 for k, v in features.items()
        if k.startswith("has_") and v == 1.0
    )
    features["num_sections_present"] = float(sections_present)
    features["text_length_chars"] = float(min(len(text), 100000))
    features["num_dates_found"] = float(len(_DATE_RE.findall(text)))
    features["num_drug_mentions"] = float(len(_DRUG_RE.findall(text)))
    features["completeness_ratio"] = completeness_ratio

    return features


# ---------------------------------------------------------------------------
# XGBoost model registry
# ---------------------------------------------------------------------------


@dataclass
class _XGBRegistry:
    """Holds the XGBoost model and SHAP explainer."""

    model: object | None = None
    explainer: object | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _loaded: bool = False


_registry = _XGBRegistry()


def load_xgboost_model(model_path: str = "") -> None:
    """
    Load a pre-trained XGBoost model, or create a heuristic one.

    When model_path is empty or the file doesn't exist, creates a
    lightweight XGBoost model trained on domain-knowledge priors
    (synthetic feature importance from regulatory domain).
    """
    with _registry._lock:
        if _registry._loaded:
            return

        import xgboost as xgb

        if model_path and Path(model_path).exists():
            logger.info("loading_xgboost_model", path=model_path)
            _registry.model = xgb.XGBRegressor()
            _registry.model.load_model(model_path)
        else:
            logger.info("building_heuristic_xgboost_model")
            _registry.model = _build_heuristic_model()

        _registry._loaded = True
        logger.info("xgboost_model_ready")


def _build_heuristic_model() -> object:
    """
    Build a lightweight XGBoost model trained on synthetic data
    encoding domain knowledge about regulatory submission quality.

    Feature weights approximate real-world importance:
    - Required fields (consent, AE, drug) contribute most.
    - Completeness ratio is the strongest single predictor.
    """
    import xgboost as xgb

    rng = np.random.RandomState(42)
    n_samples = 500
    n_features = len(FEATURE_NAMES)

    X = rng.rand(n_samples, n_features)

    # Binary features: threshold at 0.5
    for i in range(19):  # First 19 are boolean-ish
        X[:, i] = (X[:, i] > 0.5).astype(float)

    # Scale count features
    X[:, 19] = X[:, 19] * 50000  # text_length_chars
    X[:, 20] = (X[:, 20] * 10).astype(int)  # num_dates
    X[:, 21] = (X[:, 21] * 8).astype(int)  # num_drug_mentions

    # Generate target score based on domain knowledge weights
    weights = np.array([
        0.06,   # patient_name
        0.04,   # patient_age
        0.03,   # patient_gender
        0.05,   # reporter_name
        0.04,   # facility
        0.04,   # report_date
        0.10,   # adverse_event (critical)
        0.05,   # onset_date
        0.06,   # outcome
        0.06,   # severity
        0.08,   # suspect_drug (critical)
        0.04,   # dosage
        0.05,   # diagnosis
        0.08,   # consent (critical)
        0.03,   # causality
        0.01,   # batch_number
        0.02,   # medical_history
        0.02,   # indication
        0.02,   # num_sections (normalised)
        0.001,  # text_length (normalised)
        0.005,  # num_dates (normalised)
        0.005,  # num_drug_mentions (normalised)
        0.02,   # digital_signature
        0.10,   # completeness_ratio (strongest)
    ])

    # Normalise count features for scoring
    X_normalised = X.copy()
    X_normalised[:, 18] = X_normalised[:, 18] / 19.0  # sections
    X_normalised[:, 19] = np.clip(X_normalised[:, 19] / 50000, 0, 1)
    X_normalised[:, 20] = np.clip(X_normalised[:, 20] / 10, 0, 1)
    X_normalised[:, 21] = np.clip(X_normalised[:, 21] / 8, 0, 1)

    y = np.clip(X_normalised @ weights + rng.normal(0, 0.03, n_samples), 0, 1)

    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
    )
    model.fit(X, y, eval_set=[(X, y)], verbose=False)

    return model


def unload_xgboost_model() -> None:
    """Release the XGBoost model and SHAP explainer."""
    with _registry._lock:
        _registry.model = None
        _registry.explainer = None
        _registry._loaded = False


# ---------------------------------------------------------------------------
# Scoring with SHAP
# ---------------------------------------------------------------------------


def _get_shap_explainer() -> object:
    """Lazily initialise the SHAP TreeExplainer."""
    if _registry.explainer is None:
        import shap
        _registry.explainer = shap.TreeExplainer(_registry.model)
    return _registry.explainer


def compute_validation_score(
    text: str,
    *,
    completeness_ratio: float = 0.0,
    shap_enabled: bool = True,
    max_shap_features: int = 10,
) -> ValidationScoreResult:
    """
    Compute the XGBoost-based validation score for a submission.

    Args:
        text: Full submission text.
        completeness_ratio: Ratio from the completeness checker.
        shap_enabled: Whether to compute SHAP explanations.
        max_shap_features: Max SHAP features to return.

    Returns:
        ValidationScoreResult with score, SHAP explanations, and
        the feature vector used.
    """
    if _registry.model is None:
        raise RuntimeError("XGBoost model not loaded.")

    # Extract features
    features = extract_features(text, completeness_ratio)

    # Build feature vector in correct order
    feature_vector = np.array(
        [features.get(name, 0.0) for name in FEATURE_NAMES]
    ).reshape(1, -1)

    # Predict
    raw_score = float(_registry.model.predict(feature_vector)[0])
    validation_score = max(0.0, min(1.0, raw_score))

    # SHAP explanations
    shap_explanations: list[SHAPExplanation] = []
    if shap_enabled:
        try:
            explainer = _get_shap_explainer()
            shap_values = explainer.shap_values(feature_vector)

            if isinstance(shap_values, np.ndarray):
                sv = shap_values[0]
            else:
                sv = np.array(shap_values[0])

            # Build explanations sorted by absolute SHAP value
            indexed = [
                (FEATURE_NAMES[i], float(sv[i]), float(feature_vector[0, i]))
                for i in range(len(FEATURE_NAMES))
            ]
            indexed.sort(key=lambda x: abs(x[1]), reverse=True)

            for name, shap_val, feat_val in indexed[:max_shap_features]:
                shap_explanations.append(SHAPExplanation(
                    feature_name=name,
                    shap_value=round(shap_val, 6),
                    feature_value=round(feat_val, 4),
                ))

        except Exception as exc:
            logger.warning("shap_computation_failed", error=str(exc))

    logger.info(
        "validation_score_computed",
        score=round(validation_score, 4),
        completeness_ratio=round(completeness_ratio, 4),
        num_features=len(features),
    )

    return ValidationScoreResult(
        validation_score=round(validation_score, 4),
        completeness_ratio=round(completeness_ratio, 4),
        shap_explanations=shap_explanations,
        feature_vector=features,
    )
