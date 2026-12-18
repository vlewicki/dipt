"""Adapters between PIIExtractor spans and the Lab 1 ``[label, start, end]`` format.

The extractor in :mod:`dipt.cw.extractor` returns dictionaries::

    {"start": 0, "end": 4, "entity": "NAME", "value": "Иван"}

Lab 1 and the coursework task use a compact list format::

    ["NAME", 0, 4]

This module keeps the conversion explicit and centralised so that anonymization,
CLI output and tests all agree on span boundaries.
"""
from __future__ import annotations

from typing import Iterable


def _get(item, key, index):
    if isinstance(item, dict):
        return item.get(key)
    if isinstance(item, (list, tuple)):
        return item[index]
    raise TypeError(f"Unsupported span item: {item!r}")


def to_lab1_spans(spans: Iterable) -> list[list[str | int]]:
    """Convert extractor dicts (or already-lab1 spans) to ``[[label, start, end], ...]``.

    Unknown or malformed items are skipped; coordinates are coerced to ``int``.
    """
    result: list[list[str | int]] = []
    for item in spans or []:
        label = _get(item, "entity", 0)
        start = _get(item, "start", 1)
        end = _get(item, "end", 2)
        if label is None or start is None or end is None:
            continue
        try:
            start_int, end_int = int(start), int(end)
        except (TypeError, ValueError):
            continue
        if end_int <= start_int:
            continue
        result.append([str(label), start_int, end_int])
    return result


def from_lab1_spans(spans: Iterable) -> list[dict]:
    """Convert ``[[label, start, end], ...]`` (or dicts) to extractor dicts."""
    result: list[dict] = []
    for item in spans or []:
        label = _get(item, "entity", 0)
        start = _get(item, "start", 1)
        end = _get(item, "end", 2)
        if label is None or start is None or end is None:
            continue
        try:
            start_int, end_int = int(start), int(end)
        except (TypeError, ValueError):
            continue
        if end_int <= start_int:
            continue
        value = item.get("value", "") if isinstance(item, dict) else ""
        result.append({
            "start": start_int,
            "end": end_int,
            "entity": str(label),
            "value": value,
        })
    return result


def normalize_spans(spans: Iterable, text: str) -> list[dict]:
    """Convert input spans to sorted, non-overlapping extractor-like dicts.

    Overlaps are resolved in favour of the leftmost, then longest span.
    Spans outside the text or with unknown/missing coordinates are dropped.
    Values are always taken from ``text``.
    """
    items = from_lab1_spans(spans)
    cleaned = []
    for item in items:
        start = max(0, item["start"])
        end = min(len(text), item["end"])
        if end <= start:
            continue
        item["start"] = start
        item["end"] = end
        item["value"] = text[start:end]
        cleaned.append(item)

    cleaned.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
    result: list[dict] = []
    last_end = -1
    for item in cleaned:
        if item["start"] >= last_end:
            result.append(item)
            last_end = item["end"]
    return result


def recalculate_spans(
    replacements: list[tuple[str, int, int, str]],
) -> list[list[str | int]]:
    """Build output Lab-1 spans for replacements sorted left-to-right.

    ``replacements`` items are ``(label, old_start, old_end, new_value)`` in the
    original text. The returned coordinates refer to the anonymized text.
    """
    result: list[list[str | int]] = []
    shift = 0
    for label, start, end, value in sorted(replacements, key=lambda x: x[1]):
        new_start = start + shift
        new_end = new_start + len(value)
        result.append([str(label), new_start, new_end])
        shift += len(value) - (end - start)
    return result
