"""
Regex patterns and validators for structured PII attributes.
"""
import re
from typing import Optional, Callable

# ---------- Validators ----------
def validate_inn(inn: str) -> bool:
    digits = re.sub(r"\D", "", inn)
    if len(digits) == 10:
        w = [2, 4, 10, 3, 5, 9, 4, 6, 8]
        return sum(int(d) * x for d, x in zip(digits[:9], w)) % 11 % 10 == int(digits[9])
    if len(digits) == 12:
        w1 = [7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
        w2 = [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
        c1 = sum(int(d) * x for d, x in zip(digits[:10], w1)) % 11 % 10
        c2 = sum(int(d) * x for d, x in zip(digits[:11], w2)) % 11 % 10
        return c1 == int(digits[10]) and c2 == int(digits[11])
    return False

def validate_snils(snils: str) -> bool:
    digits = re.sub(r"\D", "", snils)
    if len(digits) != 11:
        return False
    total = sum(int(d) * (9 - i) for i, d in enumerate(digits[:9]))
    if total < 100:
        ctrl = total
    elif total in (100, 101):
        ctrl = 0
    else:
        ctrl = total % 101
        if ctrl == 100:
            ctrl = 0
    return ctrl == int(digits[9:11])

def validate_bank_card(card: str) -> bool:
    digits = re.sub(r"\D", "", card)
    if not (16 <= len(digits) <= 19):
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0

def validate_phone(phone: str) -> bool:
    digits = re.sub(r"\D", "", phone)
    if digits.startswith("8"):
        digits = "7" + digits[1:]
    return len(digits) == 11 and digits.startswith("7")

def validate_passport(passport: str) -> bool:
    return len(re.sub(r"\D", "", passport)) == 10

# Canonical Roman numeral, uppercase only (I..MMMCMXCIX)
MARRIAGE_ROMAN_RE = (
    r"(?=[IVXLCDM])"
    r"M{0,3}(?:CM|CD|D?C{0,3})"
    r"(?:XC|XL|L?X{0,3})"
    r"(?:IX|IV|V?I{0,3})"
)
MARRIAGE_CODE_RE = r"[А-ЯЁ]{2}"

# Sample series/codes used by the synthetic data generator.
# Validation accepts any canonical Roman numeral, not only these values.
MARRIAGE_SERIES = ("I", "II", "III", "IV", "V", "VI", "IX", "X", "XII")
MARRIAGE_CODES = ("МО", "МЮ", "АК", "БК", "ВК", "ГК", "ЕК", "ЗК")

MARRIAGE_CERT_FULL_RE = re.compile(
    rf"^{MARRIAGE_ROMAN_RE}-{MARRIAGE_CODE_RE}(?:\s+№\s*|\s+)\d{{6}}$"
)


def validate_marriage_cert(cert: str) -> bool:
    return bool(MARRIAGE_CERT_FULL_RE.fullmatch(cert.strip()))

def validate_cadastral_number(num: str) -> bool:
    return bool(re.match(r"^\d{2}:\d{2}:\d{7}:\d{2}$", num.strip()))

# ---------- Regex patterns ----------
INN_RE = re.compile(r"\b\d{10}\b|\b\d{12}\b")
SNILS_RE = re.compile(r"\b\d{3}-\d{3}-\d{3} \d{2}\b")
BANK_CARD_RE = re.compile(r"\b(?:\d[ -]?){15,18}\d\b")
PHONE_RE = re.compile(r"(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}")
PASSPORT_RE = re.compile(r"\b\d{4}\s?\d{6}\b")
URL_RE = re.compile(r"https?://[^\s]+")
MARRIAGE_CERT_RE = re.compile(
    rf"\b{MARRIAGE_ROMAN_RE}-{MARRIAGE_CODE_RE}(?:\s+№\s*|\s+)\d{{6}}\b"
)
CADASTRAL_NUMBER_RE = re.compile(r"\b\d{2}:\d{2}:\d{7}:\d{2}\b")

RULES: list[tuple[str, re.Pattern, Optional[Callable[[str], bool]]]] = [
    ("INN", INN_RE, validate_inn),
    ("SNILS", SNILS_RE, validate_snils),
    ("BANK_CARD", BANK_CARD_RE, validate_bank_card),
    ("PHONE", PHONE_RE, validate_phone),
    ("PASSPORT", PASSPORT_RE, validate_passport),
    ("URL", URL_RE, None),
    ("MARRIAGE_CERT", MARRIAGE_CERT_RE, validate_marriage_cert),
    ("CADASTRAL_NUMBER", CADASTRAL_NUMBER_RE, validate_cadastral_number),
]

# Trailing characters that are almost never part of a URL in prose
_URL_TRAILING = ".,;:!?)]}\"'«»„“"

def extract_all_regex(text: str) -> list[dict]:
    """
    Extract all structured PII matches.

    For URLs the trailing punctuation is stripped from the match boundary so
    that spans align with the "clean" URL value.
    """
    matches = []
    for entity, pattern, validator in RULES:
        for m in pattern.finditer(text):
            start, end = m.start(), m.end()
            value = text[start:end]
            if entity == "URL":
                stripped = value.rstrip(_URL_TRAILING)
                if not stripped:
                    continue
                end = start + len(stripped)
                value = stripped
            if validator and not validator(value):
                continue
            matches.append({"start": start, "end": end, "entity": entity, "value": value})
    # Remove overlaps: keep the longest match; if equal length keep leftmost
    matches.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
    filtered = []
    last_end = -1
    for m in matches:
        if m["start"] >= last_end:
            filtered.append(m)
            last_end = m["end"]
    return filtered