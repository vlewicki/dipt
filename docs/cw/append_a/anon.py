"""Synonymic anonymization of PII spans in Russian texts.

Public API
----------
``anon(text, spans=None, seed=None)`` returns ``(anonymized_text, lab1_spans)``
where ``lab1_spans`` is a list of ``[label, start, end]`` referring to the
anonymized text.

The anonymizer is idempotent within a single call: identical entity values are
mapped to the same anonymized value. Different calls with ``seed=None`` use a
fresh random state and therefore produce different values; passing ``seed``
makes the call reproducible for tests.
"""
from __future__ import annotations

import random
from collections.abc import Iterable

from faker import Faker

from .format_adapter import normalize_spans, recalculate_spans, to_lab1_spans
from .generators import GENERATORS

_faker = Faker("ru_RU")

# Attributes whose replacement depends on the surrounding text.
_CONTEXT_GENERATORS = {"NAME", "SURNAME"}
_TEXT_ATTRIBUTES = {"NAME", "SURNAME"}


def _call_generator(generator, original: str, text: str, start: int, end: int) -> str:
    """Call a generator, passing context for text attributes when supported."""
    if generator.__name__ in ("generate_name", "generate_surname"):
        return generator(original, context_text=text, start=start, end=end)
    return generator(original)


def _idempotency_key(label: str, original: str) -> tuple[str, str]:
    """Map equal surface forms within one call to one replacement."""
    return (label, original.casefold())


def anon(
    text: str,
    spans: Iterable | None = None,
    *,
    seed: int | None = None,
) -> tuple[str, list[list[str | int]]]:
    """Anonymize PII spans in ``text``.

    Parameters
    ----------
    text : str
        Input text.
    spans : iterable | None
        PII spans in either extractor dict format or Lab-1
        ``[label, start, end]`` format. When ``None``, spans are obtained from
        a :class:`dipt.cw.extractor.PIIExtractor` instance (which requires the
        NER model); in tests pass explicit spans or use :func:`anonymize_spans`.
    seed : int | None
        Optional seed for reproducibility.
    """
    if spans is None:
        spans = _extract_with_default_model(text)

    items = normalize_spans(spans, text)
    if not items:
        return text, []

    if seed is not None:
        random.seed(seed)
        Faker.seed(seed)

    replacements: list[tuple[str, int, int, str]] = []
    replacement_map: dict[tuple[str, str], str] = {}
    # For text attributes keep the generated base form per (label, lemma)
    # so that different inflected forms of the same entity share a base.
    base_map: dict[tuple[str, str], str] = {}

    # Sort left-to-right so context offsets are from the original text, then
    # apply the actual splice right-to-left.
    ordered = sorted(items, key=lambda x: x["start"])
    for item in ordered:
        label = item["entity"]
        generator = GENERATORS.get(label)
        if generator is None:
            continue
        original = text[item["start"]:item["end"]]
        key = _idempotency_key(label, original)
        if key in replacement_map:
            replacement = replacement_map[key]
        else:
            replacement = _call_generator(generator, original, text, item["start"], item["end"])
            replacement_map[key] = replacement
        replacements.append((label, item["start"], item["end"], replacement))

    result = text
    for _label, start, end, replacement in sorted(replacements, key=lambda x: x[1], reverse=True):
        result = result[:start] + replacement + result[end:]

    lab1_spans = recalculate_spans(replacements)
    return result, lab1_spans


def anonymize_spans(
    text: str,
    spans: Iterable,
    *,
    seed: int | None = None,
) -> tuple[str, list[list[str | int]]]:
    """Anonymize using explicit spans (no model loading)."""
    return anon(text, spans=spans, seed=seed)


def _extract_with_default_model(text: str):
    from .tokenizer import load_tokenizer
    from .model_ner import ModelNER
    from .extractor import PIIExtractor

    tokenizer = load_tokenizer()
    model = ModelNER("./res_model_base", tokenizer)
    extractor = PIIExtractor(model)
    return extractor.extract(text)
