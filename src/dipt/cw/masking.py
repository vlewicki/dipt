"""Masking baseline: replace every PII span with '*' characters of equal length."""
from __future__ import annotations

from .format_adapter import normalize_spans


def mask_text(text: str, spans: list | None = None) -> str:
    """Return ``text`` with every PII span replaced by the same number of ``*``.

    Character length is preserved, so the result can be compared with the
    original in BERTScore experiments. When ``spans`` is empty or omitted,
    the text is returned unchanged (pass an explicit empty list only when it
    was obtained from an extractor).
    """
    if not spans:
        return text
    items = normalize_spans(spans, text)
    if not items:
        return text
    chars = list(text)
    for item in items:
        for pos in range(item["start"], item["end"]):
            chars[pos] = "*"
    return "".join(chars)


def mask_all(text: str) -> str:
    """Mask the whole text (one '*' per character)."""
    return "*" * len(text)
