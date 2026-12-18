"""Morphology helpers for anonymizing text attributes.

Uses pymorphy3 to analyse the original word and generate an inflected
replacement with matching gender, number and case.

Special attention is paid to ambiguous cases:

* given names such as ``Женя`` / ``Саша`` have the tag ``ms-f`` (common gender),
  so a gender cannot be derived from the word alone;
* surnames such as ``Иванова`` have several parses (feminine nominative vs.
  masculine genitive/accusative), so the correct parse often depends on the
  context (an agreeing adjective, patronymic, past-tense verb, etc.).
"""
from __future__ import annotations

import re

import pymorphy3

_morph = pymorphy3.MorphAnalyzer()

_CYRILLIC_WORD_RE = re.compile(r"^[А-Яа-яЁё-]+$")
_NAME_TAGS_WITH_COMMON_GENDER = {"ms-f", "ms"}


def parse_word(word: str):
    """Return pymorphy3 parses sorted by score (empty list for unknown words)."""
    if not word or not _CYRILLIC_WORD_RE.match(word):
        return []
    return _morph.parse(word)


def best_parse(word: str, gender: str | None = None, case: str | None = None):
    """Pick the most probable parse, optionally filtered by gender and case."""
    parses = parse_word(word)
    if not parses:
        return None
    candidates = parses
    if gender:
        filtered = [p for p in candidates if p.tag.gender == gender]
        if not filtered and gender == "masc":
            filtered = [p for p in candidates if p.tag.gender == "masc" or "ms-f" in p.tag.grammemes]
        if not filtered and gender == "femn":
            filtered = [p for p in candidates if p.tag.gender == "femn" or "ms-f" in p.tag.grammemes]
        if filtered:
            candidates = filtered
    if case:
        filtered = [p for p in candidates if p.tag.case == case]
        if filtered:
            candidates = filtered
    return max(candidates, key=lambda p: p.score)


def parse_name(word: str):
    """Return parses of a given name, preferring NOUN ``Name`` analyses.

    pymorphy3 ranks ``Женю`` first as a verb and ``Жене`` as a form of
    ``жена``; filtering by the ``Name`` grammeme makes gender/case resolution
    reliable for names. Falls back to all parses when no Name parse exists.
    """
    parses = parse_word(word)
    name_parses = [p for p in parses if p.tag.POS == "NOUN" and "Name" in p.tag.grammemes]
    return name_parses or parses


def best_name_parse(word: str, gender: str | None = None):
    """Pick the most probable Name parse, optionally filtered by gender."""
    parses = parse_name(word)
    if not parses:
        return None
    if gender:
        matching = [p for p in parses if p.tag.gender == gender]
        if matching:
            return max(matching, key=lambda p: p.score)
    return max(parses, key=lambda p: p.score)


def _grammemes(gender: str | None, number: str | None, case: str | None) -> set[str]:
    grammemes: set[str] = set()
    for value in (gender, number, case):
        if value:
            grammemes.add(value)
    return grammemes


def inflect_to_match(
    candidate: str,
    gender: str | None,
    number: str | None,
    case: str | None,
) -> str:
    """Inflect ``candidate`` to the target gender/number/case.

    pymorphy3 does not allow changing gender for ordinary nouns, so gender is
    selected by choosing a parse of ``candidate`` whose tag already matches;
    only number and case are passed to ``Parse.inflect``. Falls back to the
    candidate itself when exact inflection is impossible.
    """
    candidate = candidate.strip()
    if not candidate:
        return candidate
    parses = parse_word(candidate)
    if not parses:
        return candidate

    # For surnames prefer Surn parses: pymorphy3 may rank a same-gender
    # given-name or plural parse higher (e.g. "Меркушева" as a Name), which
    # would inflect to a plural surname.
    surn_parses = [p for p in parses if "Surn" in p.tag.grammemes]
    if surn_parses:
        parses = surn_parses

    chosen = None
    if gender:
        matching = [p for p in parses if p.tag.gender == gender]
        if matching:
            chosen = max(matching, key=lambda p: p.score)
        else:
            common = [p for p in parses if "ms-f" in p.tag.grammemes]
            if common:
                chosen = max(common, key=lambda p: p.score)
    if chosen is None:
        chosen = max(parses, key=lambda p: p.score)

    requested: set[str] = set()
    if number:
        requested.add(number)
    if case:
        requested.add(case)
    if not requested:
        return chosen.word
    # pymorphy3 targets case/number even when the current form has different
    # grammemes; do not intersect with the current tag (that would drop the
    # requested case). Gender is deliberately not passed: noun gender cannot
    # be changed by ``inflect`` and is chosen by picking a matching parse.
    inflected = chosen.inflect(requested)
    if inflected is not None:
        return inflected.word
    return chosen.word


# ---------------------------------------------------------------------------
# Context-based gender detection
# ---------------------------------------------------------------------------

def _neighbor_words(text: str, start: int, end: int, direction: int, window: int = 1) -> list[str]:
    """Return words directly adjacent to the span (same clause only).

    Punctuation between the span and a word breaks the agreement chain, so
    a verb from a previous clause (e.g. ``... пришла, а Иван ...``) is not
    treated as a gender cue. ``window=1`` is sufficient for agreeing
    adjectives, determiners, names/patronymics and past-tense verbs.
    """
    if direction < 0:
        segment = text[:start]
        gap_match = re.search(r"([.,;:!?()\[\]{}«»„“])\s*$", segment)
        if gap_match:
            return []
        words = re.findall(r"[А-Яа-яЁё-]+", segment)[-window:]
        return list(reversed(words))
    segment = text[end:]
    gap_match = re.match(r"^\s*([.,;:!?()\[\]{}«»„“])", segment)
    if gap_match:
        return []
    words = re.findall(r"[А-Яа-яЁё-]+", segment)[:window]
    return words


def _context_gender_from_word(word: str) -> str | None:
    """Extract a gender cue from one neighbouring word, if it is agreeing."""
    parses = parse_word(word)
    if not parses:
        return None
    best = max(parses, key=lambda p: p.score)
    tag = best.tag
    pos = tag.POS
    if pos in ("ADJF", "ADJS", "PRTF", "PRTS") and tag.gender in ("masc", "femn"):
        return tag.gender
    if pos == "VERB" and "past" in tag.grammemes and tag.gender in ("masc", "femn"):
        return tag.gender
    if "Apro" in tag.grammemes and tag.gender in ("masc", "femn"):
        return tag.gender
    # A neighbouring given name or patronymic unambiguously marks gender
    # (e.g. "Анна Петровна Иванова" -> femn).
    if pos == "NOUN" and tag.gender in ("masc", "femn") and (
        "Name" in tag.grammemes or "Patr" in tag.grammemes
    ):
        return tag.gender
    return None


def detect_gender_from_context(text: str, start: int, end: int) -> str | None:
    """Infer gender from agreeing words around the entity.

    Looks at the nearest preceding and nearest following word first; this
    captures both left-agreement (``новая Иванова``, ``эта Иванова``) and
    right-agreement (``Иванова пришла``). Falls back to a wider window.
    Returns ``None`` when context is inconclusive.
    """
    for before in _neighbor_words(text, start, end, -1):
        gender = _context_gender_from_word(before)
        if gender:
            return gender
    for after in _neighbor_words(text, start, end, +1):
        gender = _context_gender_from_word(after)
        if gender:
            return gender
    return None


def resolve_gender(word: str, context_gender: str | None = None) -> str | None:
    """Resolve gender of a name/surname using context first, then word form."""
    if context_gender in ("masc", "femn"):
        return context_gender
    parses = parse_word(word)
    if not parses:
        return None
    # Prefer a concrete gender when pymorphy provides one.
    for p in parses:
        if p.tag.gender in ("masc", "femn"):
            return p.tag.gender
    return None


def resolve_tag(word: str, context_text: str | None = None, start: int | None = None, end: int | None = None):
    """Return a parse for ``word``, preferring one matching context gender."""
    context_gender = None
    if context_text is not None and start is not None and end is not None:
        context_gender = detect_gender_from_context(context_text, start, end)

    parses = parse_word(word)
    if not parses:
        return None
    if context_gender:
        matching = [p for p in parses if p.tag.gender == context_gender]
        if matching:
            return max(matching, key=lambda p: p.score)
        # Keep the original case/number from the most likely parse but use
        # the context gender for generating the replacement.
    return max(parses, key=lambda p: p.score)
