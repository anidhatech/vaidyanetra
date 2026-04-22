"""
VaidyaNetra ML Pipeline -- Transformer-based NER for PII/PHI detection.

This package provides a complete, reproducible pipeline for training and
evaluating token-classification models that detect personally identifiable
information (PII) and protected health information (PHI) in Indian medical
documents.

Architecture overview:

* **ner_pipeline/** -- Core modules: data loading, label schema, model
  wrapper, training loop, inference engine, and entity-level metrics.
* **configs/** -- YAML configuration files for reproducible experiments.
* **data/** -- CoNLL-format training/validation/test data.
* **evaluation/** -- Post-training evaluation and error-analysis tools.
* **scripts/** -- CLI entry points for training, evaluation, and inference.
"""
