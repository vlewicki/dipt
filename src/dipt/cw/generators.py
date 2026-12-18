"""Synonymic generators for all PII attributes of the coursework variant.

Each generator receives the original entity string (and, for text attributes,
optional context) and returns a replacement that preserves the required
indirect information and valid control digits. Generators use the module-level
``random`` instance and are seeded per call by :mod:`dipt.cw.anon` when a seed
is requested.
"""
from __future__ import annotations

import random
import re
import string
from urllib.parse import urlsplit, urlunsplit

from faker import Faker

from .morphology import (
    best_name_parse,
    best_parse,
    detect_gender_from_context,
    inflect_to_match,
    parse_name,
    parse_word,
)
from .regex_rules import (
    MARRIAGE_CODES,
    MARRIAGE_SERIES,
    validate_bank_card,
    validate_cadastral_number,
    validate_inn,
    validate_marriage_cert,
    validate_passport,
    validate_phone,
    validate_snils,
)

_faker = Faker("ru_RU")

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _digits(value: str) -> str:
    return "".join(c for c in value if c.isdigit())


def _replace_digit_positions(original: str, keep_digits: int = 0) -> str:
    """Replace all digits after the first ``keep_digits`` digits, keeping format."""
    out: list[str] = []
    seen = 0
    for ch in original:
        if ch.isdigit():
            if seen < keep_digits:
                out.append(ch)
            else:
                out.append(str(random.randint(0, 9)))
            seen += 1
        else:
            out.append(ch)
    return "".join(out)


def _random_digits(n: int) -> str:
    return "".join(str(random.randint(0, 9)) for _ in range(n))


def _inn_control(digits: list[int], weights: list[int]) -> int:
    return sum(d * w for d, w in zip(digits, weights)) % 11 % 10


def _snils_control(digits: list[int]) -> int:
    total = sum(d * (9 - i) for i, d in enumerate(digits[:9]))
    if total < 100:
        return total
    if total in (100, 101):
        return 0
    ctrl = total % 101
    return 0 if ctrl == 100 else ctrl


# ---------------------------------------------------------------------------
# Text attributes
# ---------------------------------------------------------------------------


def generate_name(
    original: str,
    context_text: str | None = None,
    start: int | None = None,
    end: int | None = None,
) -> str:
    """Generate a random given name with matching gender/number/case."""
    context_gender = None
    if context_text is not None and start is not None and end is not None:
        context_gender = detect_gender_from_context(context_text, start, end)

    parse = best_name_parse(original, gender=context_gender)
    if parse is None and parse_name(original):
        parse = parse_name(original)[0]
    tag = parse.tag if parse is not None else None
    gender = context_gender or (tag.gender if tag is not None and tag.gender in ("masc", "femn") else None)
    if gender is None:
        # common-gender names such as Женя/Саша: default to masculine form
        gender = "masc"
    number = tag.number if tag is not None else None
    case = tag.case if tag is not None else None

    getter = _faker.first_name_male if gender == "masc" else _faker.first_name_female
    replacement = _pick_and_inflect(getter, original, gender, number, case)
    return replacement


def _match_capitalization(value: str, original: str) -> str:
    if not value:
        return value
    if original.isupper():
        return value.upper()
    if original[:1].isupper():
        return value[:1].upper() + value[1:]
    return value


def generate_surname(
    original: str,
    context_text: str | None = None,
    start: int | None = None,
    end: int | None = None,
) -> str:
    """Generate a random surname with matching gender/number/case."""
    context_gender = None
    if context_text is not None and start is not None and end is not None:
        context_gender = detect_gender_from_context(context_text, start, end)

    # For context-dependent surnames (Иванова vs Иванов) prefer a parse that
    # agrees with the context gender.
    parses = parse_word(original)
    surn_parses = [p for p in parses if "Surn" in p.tag.grammemes]
    if surn_parses:
        parses = surn_parses
    fem_surface = bool(re.search(r"(ова|ева|ина|ына|ская|цкая)$", original, re.IGNORECASE))
    parse = None
    if context_gender:
        matching = [p for p in parses if p.tag.gender == context_gender]
        if matching:
            parse = max(matching, key=lambda p: p.score)
    if parse is None and fem_surface and not context_gender:
        # Иванова / Петрова without a gender cue is most likely a feminine
        # nominative surname; pymorphy3 ranks the masculine genitive higher.
        fem_nom = [
            p for p in parses
            if p.tag.gender == "femn" and p.tag.case == "nomn" and "Surn" in p.tag.grammemes
        ]
        if fem_nom:
            parse = max(fem_nom, key=lambda p: p.score)
    if parse is None and parses:
        parse = max(parses, key=lambda p: p.score)

    tag = parse.tag if parse is not None else None
    gender = context_gender or (tag.gender if tag is not None and tag.gender in ("masc", "femn") else None)
    if gender is None:
        # Infer gender from the ending when the parse is ambiguous:
        # -ова/-ева/-ина are feminine nominative forms.
        if re.search(r"(ова|ева|ина|ына|ская|цкая)$", original, re.IGNORECASE):
            gender = "femn"
        else:
            gender = "masc"
    number = tag.number if tag is not None else None
    case = tag.case if tag is not None else None
    # For surnames with multiple parses of the same gender and a context
    # gender, prefer nominative if the surface form looks like the base form.
    if not case and re.search(r"(ов|ев|ин|ын|ский|цкий|ова|ева|ина|ына|ская|цкая)$", original, re.IGNORECASE):
        case = "nomn"

    getter = _faker.last_name_female if gender == "femn" else _faker.last_name_male
    replacement = _pick_and_inflect(getter, original, gender, number, case)
    return replacement


def _feminine_surname(base: str) -> str:
    """Derive a feminine surname base from a masculine Faker surname."""
    if not base:
        return base
    if base.endswith(("а", "я")):
        return base
    if base.endswith(("ский", "цкий")):
        return base[:-2] + "ая"
    if base.endswith(("ой", "ий")):
        return base[:-2] + "ая"
    return base + "а"


def _inflect_feminine_surname(base: str, case: str | None) -> str:
    """Inflect a feminine surname by suffix rules when pymorphy3 has no parse."""
    if case in (None, "nomn"):
        return base
    if base.endswith("ая"):
        stem = base[:-2]
        if case == "accs":
            return stem + "ую"
        return stem + "ой"
    if base.endswith("а"):
        if case == "accs":
            return base[:-1] + "у"
        return base[:-1] + "ой"
    if base.endswith("я"):
        if case == "accs":
            return base[:-1] + "ю"
        return base[:-1] + "ей"
    return base


def _pick_and_inflect(
    getter,
    original: str,
    gender: str | None,
    number: str | None,
    case: str | None,
) -> str:
    """Generate a base form from ``getter`` and inflect it to match.

    For gendered surnames the base form must already have the target gender:
    pymorphy3 keeps ``masc``/``femn`` parses separate and refuses to flip
    gender through ``inflect``. For feminine surnames we therefore take the
    masculine base and derive the feminine form from the parses that exist in
    the dictionary (``Козлов`` -> ``Козлова``). When the dictionary has no
    feminine surname parse for the stem (some Faker surnames are missing from
    pymorphy3 or contain ``ё``), suffix rules are used instead.
    """
    replacement = original
    for _ in range(30):
        base = getter()
        if gender == "femn" and base:
            fem_base = _feminine_surname(base)
            # Prefer a dictionary parse when available (also try ё -> е since
            # pymorphy3 lemmas are usually stored without ё).
            lookup_forms = [fem_base, fem_base.replace("ё", "е")]
            parsed_base = None
            for form in lookup_forms:
                fem_parses = [
                    p for p in parse_word(form)
                    if p.tag.gender == "femn" and "Surn" in p.tag.grammemes
                ]
                if fem_parses:
                    parsed_base = fem_parses[0].word
                    break
            if parsed_base is not None:
                candidate = inflect_to_match(parsed_base, gender, number, case)
            else:
                candidate = _inflect_feminine_surname(fem_base, case)
        else:
            candidate = inflect_to_match(base, gender, number, case)
        candidate = _match_capitalization(candidate, original)
        replacement = candidate
        if candidate.casefold() != original.casefold():
            return candidate
    return replacement


# ---------------------------------------------------------------------------
# Structured attributes
# ---------------------------------------------------------------------------


def generate_inn(original: str) -> str:
    """Keep the first 4 digits (tax authority code), regenerate the rest."""
    digits = _digits(original)
    if len(digits) not in (10, 12):
        return original

    prefix = list(digits[:4])
    if len(digits) == 10:
        middle = [str(random.randint(0, 9)) for _ in range(5)]
        base = [int(d) for d in prefix + middle]
        check = _inn_control(base, [2, 4, 10, 3, 5, 9, 4, 6, 8])
        result = "".join(prefix + middle) + str(check)
    else:
        middle = [str(random.randint(0, 9)) for _ in range(6)]
        base10 = [int(d) for d in prefix + middle]
        d11 = _inn_control(base10, [7, 2, 4, 10, 3, 5, 9, 4, 6, 8])
        d12 = _inn_control(base10 + [d11], [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8])
        result = "".join(prefix + middle) + str(d11) + str(d12)

    if not validate_inn(result):
        # remaining digits are random; retry a few times if needed
        for _ in range(10):
            result = generate_inn(original)
            if validate_inn(result):
                break
    return result


def generate_passport(original: str) -> str:
    """Keep the series, regenerate the 6-digit number preserving formatting."""
    digits = _digits(original)
    if len(digits) != 10:
        return original
    series = digits[:4]
    number = _random_digits(6)
    # Preserve the original separator layout (space or no space)
    if " " in original.strip():
        result = f"{series[:4]} {number}" if len(original.strip().split()[0]) == 4 else f"{series[:2]} {series[2:]} {number}"
    else:
        result = series + number
    # Match punctuation spacing exactly when possible
    if not validate_passport(result):
        result = f"{series} {number}"
    return result


def generate_bank_card(original: str) -> str:
    """Keep first 6 and last 4 digits; regenerate middle with valid Luhn."""
    digit_values = [c for c in original if c.isdigit()]
    n = len(digit_values)
    if n < 16 or n > 19:
        return original

    digit_positions = [i for i, c in enumerate(original) if c.isdigit()]
    for _ in range(200):
        middle = [_random_digits(1) for _ in range(n - 10)]
        digits = list(digit_values[:6]) + middle + list(digit_values[-4:])
        if validate_bank_card("".join(digits)):
            chars = list(original)
            for pos, digit in zip(digit_positions, digits):
                chars[pos] = digit
            return "".join(chars)
    return original


def generate_snils(original: str) -> str:
    """Generate a valid SNILS while preserving the XXX-XXX-XXX YY layout."""
    for _ in range(20):
        base = [random.randint(0, 9) for _ in range(9)]
        ctrl = _snils_control(base)
        digits = base + [ctrl // 10, ctrl % 10]
        result = (
            f"{digits[0]}{digits[1]}{digits[2]}-"
            f"{digits[3]}{digits[4]}{digits[5]}-"
            f"{digits[6]}{digits[7]}{digits[8]} "
            f"{digits[9]}{digits[10]}"
        )
        if validate_snils(result) and result != original:
            return result
    return original


def generate_phone(original: str) -> str:
    """Keep the first 4 digits and every non-digit character."""
    result = _replace_digit_positions(original, keep_digits=4)
    if result == original:
        result = _replace_digit_positions(original, keep_digits=4)
    return result


def generate_url(original: str) -> str:
    """Keep scheme and host, randomize path/query/fragment."""
    try:
        parts = urlsplit(original)
    except ValueError:
        return original
    if not parts.scheme or not parts.netloc:
        return original
    token = _random_digits(6)
    if parts.query:
        new_path = parts.path or "/"
        new_query = "id=" + token
    else:
        new_path = f"/{''.join(random.choices(string.ascii_lowercase + string.digits, k=8))}"
        new_query = ""
    new_fragment = parts.fragment
    return urlunsplit((parts.scheme, parts.netloc, new_path, new_query, new_fragment))


def generate_marriage_cert(original: str) -> str:
    """Keep series (Roman numeral + code), regenerate the 6-digit number."""
    match = re.match(
        r"^\s*(?P<series>[IVXLCDM]+)-(?P<code>[А-ЯЁ]{2})(?P<sep>\s*(?:№\s*)?)(?P<number>\d{6})\s*$",
        original,
    )
    if not match:
        return original

    series = match.group("series")
    code = match.group("code")
    sep = match.group("sep")
    for _ in range(20):
        number = f"{random.randint(0, 999999):06d}"
        if number != match.group("number"):
            result = f"{series}-{code}{sep}{number}"
            if validate_marriage_cert(result):
                return result
    return original


def generate_cadastral_number(original: str) -> str:
    """Preserve the format and the first two groups, regenerate the rest."""
    match = re.match(r"^\s*(?P<region>\d{2}):(?P<district>\d{2}):(?P<parcel>\d{7}):(?P<block>\d{2})\s*$", original)
    if not match:
        return original
    for _ in range(20):
        parcel = f"{random.randint(0, 9999999):07d}"
        block = f"{random.randint(0, 99):02d}"
        result = f"{match.group('region')}:{match.group('district')}:{parcel}:{block}"
        if result != original.strip() and validate_cadastral_number(result):
            return result
    return original


GENERATORS = {
    "SURNAME": generate_surname,
    "NAME": generate_name,
    "INN": generate_inn,
    "PASSPORT": generate_passport,
    "BANK_CARD": generate_bank_card,
    "SNILS": generate_snils,
    "URL": generate_url,
    "PHONE": generate_phone,
    "MARRIAGE_CERT": generate_marriage_cert,
    "CADASTRAL_NUMBER": generate_cadastral_number,
}
