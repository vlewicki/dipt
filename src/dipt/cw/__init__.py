"""
dipt.cw - Coursework package for PII recognition and anonymization.

This package provides tools for recognizing personal data (PII) in Russian texts
using a hybrid approach: regular expressions for structured attributes and a
fine-tuned BERT model for names. It includes synthetic data generation,
evaluation metrics, and a CLI.

Main components:
- tokenizer: loads the BERT tokenizer.
- model_ner: loads the fine-tuned NER model and performs inference.
- extractor: combines regex and model predictions.
- regex_rules: regex patterns and validators for structured PII.
- synthetic_data: generates synthetic texts with PII.
- test: evaluation metrics.
- dataset: dataset loading/generation utilities.
- main: CLI entry point.
"""


O_LABEL = "O"
ENTITY_TYPES = [
    "SURNAME",
    "NAME",
    "INN",
    "PASSPORT",
    "BANK_CARD",
    "SNILS",
    "URL",
    "PHONE",
    "MARRIAGE_CERT",
    "CADASTRAL_NUMBER",
]

PII_LABELS = [O_LABEL] + [f"{prefix}-{ent}" for ent in ENTITY_TYPES for prefix in ("B", "I")]
ID2LABEL = {i: label for i, label in enumerate(PII_LABELS)}
LABEL2ID = {label: i for i, label in enumerate(PII_LABELS)}
LABELS_WITHOUT_O = [label for label in PII_LABELS if label != O_LABEL]

__all__ = [
    "O_LABEL",
    "ENTITY_TYPES",
    "PII_LABELS",
    "ID2LABEL",
    "LABEL2ID",
    "LABELS_WITHOUT_O",
]
