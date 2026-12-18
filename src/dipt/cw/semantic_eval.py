"""BERTScore evaluation of semantic preservation after anonymization.

Two baselines are compared against the original dataset:

* synonymic anonymization produced by :func:`dipt.cw.anon.anon`;
* masking produced by :func:`dipt.cw.masking.mask_text`, where every PII span
  is replaced by ``*`` of the same length.

The scorer uses the Russian ``DeepPavlov/rubert-base-cased`` model.  BERTScore
0.3.12 calls ``tokenizer.encode(..., max_length=tokenizer.model_max_length)``,
while transformers 5 may expose an enormous sentinel as ``model_max_length``;
the small compatibility shim below clamps it to 512.
"""
from __future__ import annotations

import random
import statistics
from typing import Any

from .anon import anon
from .format_adapter import to_lab1_spans
from .masking import mask_text

DEFAULT_MODEL_TYPE = "DeepPavlov/rubert-base-cased"
DEFAULT_NUM_LAYERS = 9


def _build_scorer(model_type: str = DEFAULT_MODEL_TYPE):
    """Import ``bert_score`` lazily and patch the transformers-5 tokenizer bug."""
    try:
        import bert_score
    except ImportError as exc:  # pragma: no cover - dependency error
        raise RuntimeError(
            "bert_score is required for semantic evaluation: `uv add bert-score`"
        ) from exc
    from bert_score.utils import get_tokenizer

    def safe_get_tokenizer(mt: str, use_fast: bool = False):
        tokenizer = get_tokenizer(mt, use_fast)
        if tokenizer.model_max_length is None or tokenizer.model_max_length > 4096:
            tokenizer.model_max_length = 512
        return tokenizer

    # ``bert_score.score`` imports get_tokenizer directly from utils.
    import importlib

    score_module = importlib.import_module("bert_score.score")
    score_module.get_tokenizer = safe_get_tokenizer
    return bert_score


def compute_bertscore(
    candidates: list[str],
    references: list[str],
    *,
    model_type: str = DEFAULT_MODEL_TYPE,
    num_layers: int = DEFAULT_NUM_LAYERS,
    device: str = "cpu",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compute BERTScore P/R/F1 for paired lists of strings."""
    bert_score = _build_scorer(model_type)
    P, R, F = bert_score.score(
        candidates,
        references,
        model_type=model_type,
        num_layers=num_layers,
        verbose=False,
        device=device,
        batch_size=batch_size,
    )
    p_list = [float(x) for x in P]
    r_list = [float(x) for x in R]
    f_list = [float(x) for x in F]

    def summary(values: list[float]) -> dict[str, float]:
        return {
            "mean": statistics.fmean(values) if values else 0.0,
            "median": statistics.median(values) if values else 0.0,
            "min": min(values) if values else 0.0,
            "max": max(values) if values else 0.0,
        }

    return {
        "precision": summary(p_list),
        "recall": summary(r_list),
        "f1": summary(f_list),
        "per_text": [
            {"precision": p, "recall": r, "f1": f}
            for p, r, f in zip(p_list, r_list, f_list)
        ],
        "model_type": model_type,
        "num_layers": num_layers,
        "n": len(candidates),
    }


def anonymize_dataset(
    dataset: list[dict],
    *,
    seed: int | None = 42,
    use_extractor: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Anonymize a dataset and build masked texts.

    Returns two lists, each item ``{"text", "entities"}``.  When
    ``use_extractor`` is False the gold spans from the dataset are used; this
    isolates the anonymization stage from recognition errors and is also how
    the report's semantic evaluation is defined. When True, an extractor must
    be passed via the ``extractor`` attribute (not supported here).
    """
    if use_extractor:
        raise ValueError("use_extractor=True is not implemented; use gold spans")

    anonymized: list[dict] = []
    masked: list[dict] = []
    for index, item in enumerate(dataset):
        text = item["text"]
        spans = to_lab1_spans(item.get("entities", []))
        anon_seed = None if seed is None else seed + index
        anon_text, anon_spans = anon(text, spans, seed=anon_seed)
        masked_text = mask_text(text, spans)
        anonymized.append({"text": anon_text, "entities": anon_spans})
        masked.append({"text": masked_text, "entities": spans})
    return anonymized, masked


def evaluate_semantic(
    dataset: list[dict],
    *,
    seed: int = 42,
    model_type: str = DEFAULT_MODEL_TYPE,
    num_layers: int = DEFAULT_NUM_LAYERS,
    device: str = "cpu",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run BERTScore for synonymic anonymization and masking baselines."""
    references = [item["text"] for item in dataset]
    anonymized, masked = anonymize_dataset(dataset, seed=seed)
    anon_texts = [item["text"] for item in anonymized]
    masked_texts = [item["text"] for item in masked]

    synonymic = compute_bertscore(
        anon_texts,
        references,
        model_type=model_type,
        num_layers=num_layers,
        device=device,
        batch_size=batch_size,
    )
    masking = compute_bertscore(
        masked_texts,
        references,
        model_type=model_type,
        num_layers=num_layers,
        device=device,
        batch_size=batch_size,
    )
    return {
        "synonymic": synonymic,
        "masking": masking,
        "n_texts": len(dataset),
        "seed": seed,
    }
