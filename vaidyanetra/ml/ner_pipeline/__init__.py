"""
NER pipeline package for VaidyaNetra PII/PHI detection.

Public API::

    from vaidyanetra.ml.ner_pipeline import (
        NERConfig,
        LabelSchema,
        CoNLLDataLoader,
        NERModelManager,
        NERTrainer,
        NERInferenceEngine,
        EntityMetrics,
    )
"""

from vaidyanetra.ml.ner_pipeline.config import NERConfig
from vaidyanetra.ml.ner_pipeline.labels import LabelSchema
from vaidyanetra.ml.ner_pipeline.data_loader import CoNLLDataLoader
from vaidyanetra.ml.ner_pipeline.model import NERModelManager
from vaidyanetra.ml.ner_pipeline.trainer import NERTrainer
from vaidyanetra.ml.ner_pipeline.inference import NERInferenceEngine
from vaidyanetra.ml.ner_pipeline.metrics import EntityMetrics

__all__ = [
    "NERConfig",
    "LabelSchema",
    "CoNLLDataLoader",
    "NERModelManager",
    "NERTrainer",
    "NERInferenceEngine",
    "EntityMetrics",
]
