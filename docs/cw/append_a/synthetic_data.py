"""
Synthetic data generation for PII recognition.
"""
import random
import re
import json
from faker import Faker
from typing import List, Dict
from .regex_rules import (
    validate_bank_card,
    validate_marriage_cert,
    MARRIAGE_SERIES,
    MARRIAGE_CODES,
)

fake = Faker("ru_RU")


def generate_inn() -> str:
    """Generate a valid 12-digit INN (control digits computed correctly)."""
    digits = [random.randint(0, 9) for _ in range(12)]
    w1 = [7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
    w2 = [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]
    digits[10] = sum(d * w for d, w in zip(digits[:10], w1)) % 11 % 10
    digits[11] = sum(d * w for d, w in zip(digits[:11], w2)) % 11 % 10
    return "".join(map(str, digits))


def generate_snils() -> str:
    while True:
        digits = [random.randint(0, 9) for _ in range(11)]
        total = sum(d * (9 - i) for i, d in enumerate(digits[:9]))
        if total < 100:
            ctrl = total
        elif total in (100, 101):
            ctrl = 0
        else:
            ctrl = total % 101
            if ctrl == 100:
                ctrl = 0
        digits[9] = ctrl // 10
        digits[10] = ctrl % 10
        return (f"{digits[0]}{digits[1]}{digits[2]}-"
                f"{digits[3]}{digits[4]}{digits[5]}-"
                f"{digits[6]}{digits[7]}{digits[8]} "
                f"{digits[9]}{digits[10]}")


def generate_bank_card() -> str:
    while True:
        digits = [random.randint(0, 9) for _ in range(16)]
        total = 0
        for i, d in enumerate(reversed(digits[:-1])):
            n = d
            if i % 2 == 0:
                n *= 2
                if n > 9:
                    n -= 9
            total += n
        digits[-1] = (10 - (total % 10)) % 10
        card = "".join(map(str, digits))
        if validate_bank_card(card):
            return card


def generate_phone() -> str:
    return f"+7{random.randint(900, 999)}{random.randint(1000000, 9999999)}"


def generate_passport() -> str:
    return f"{random.randint(1000, 9999)} {random.randint(100000, 999999)}"


def generate_url() -> str:
    domains = ["example.com", "test.ru", "site.org", "mail.ru", "yandex.ru"]
    return f"https://{random.choice(domains)}/{fake.word()}"


def generate_marriage_cert() -> str:
    series = random.choice(MARRIAGE_SERIES)
    code = random.choice(MARRIAGE_CODES)
    number = random.randint(100000, 999999)
    separator = random.choice((" № ", " "))
    value = f"{series}-{code}{separator}{number}"
    assert validate_marriage_cert(value)
    return value


def generate_cadastral_number() -> str:
    return (f"{random.randint(10, 99)}:{random.randint(10, 99)}:"
            f"{random.randint(1000000, 9999999)}:{random.randint(10, 99)}")


GENERATORS = {
    "SURNAME": fake.last_name,
    "NAME": fake.first_name,
    "INN": generate_inn,
    "PASSPORT": generate_passport,
    "BANK_CARD": generate_bank_card,
    "SNILS": generate_snils,
    "URL": generate_url,
    "PHONE": generate_phone,
    "MARRIAGE_CERT": generate_marriage_cert,
    "CADASTRAL_NUMBER": generate_cadastral_number,
}

TEMPLATES = [
    "Меня зовут {NAME} {SURNAME}.",
    "Мой ИНН {INN}.",
    "Номер паспорта: {PASSPORT}.",
    "Банковская карта: {BANK_CARD}.",
    "СНИЛС: {SNILS}.",
    "Сайт: {URL}.",
    "Телефон: {PHONE}.",
    "Свидетельство о браке: {MARRIAGE_CERT}.",
    "Кадастровый номер: {CADASTRAL_NUMBER}.",
    "Я {SURNAME} {NAME}, мой ИНН {INN}, телефон {PHONE}.",
    "Посетите {URL} или позвоните по номеру {PHONE}.",
    "Паспорт {PASSPORT} выдан, СНИЛС {SNILS}.",
    "Карта {BANK_CARD}, кадастровый номер {CADASTRAL_NUMBER}.",
    "Свидетельство о браке {MARRIAGE_CERT} и ИНН {INN}.",
]


def generate_dataset(num_texts: int = 200,
                     min_per_entity: int = 50,
                     seed: int = 42,
                     entity_types: List[str] | None = None) -> List[Dict]:
    """
    Generate a synthetic dataset with PII.

    Continues generating until at least `num_texts` texts exist AND each entity
    type has at least `min_per_entity` instances. When ``entity_types`` is
    given, only those attributes are generated and only templates containing
    them are used.
    """
    random.seed(seed)
    Faker.seed(seed)
    allowed = set(entity_types) if entity_types is not None else set(GENERATORS)
    counts = {ent: 0 for ent in GENERATORS if ent in allowed}
    templates = [t for t in TEMPLATES
                 if all(e in allowed for e in re.findall(r"\{(\w+)\}", t))]
    dataset: list[dict] = []
    max_attempts = num_texts * 200
    attempts = 0

    while (len(dataset) < num_texts or any(c < min_per_entity for c in counts.values())) \
            and attempts < max_attempts:
        attempts += 1
        template = random.choice(templates)
        placeholders = re.findall(r"\{(\w+)\}", template)
        values = {}
        for ent in placeholders:
            if ent not in GENERATORS or ent not in allowed:
                continue
            values[ent] = GENERATORS[ent]()
            counts[ent] += 1

        text = template
        for ent, val in values.items():
            text = text.replace(f"{{{ent}}}", val, 1)

        # Recover entity positions from the filled text
        entities = []
        cursor = 0
        for ent, val in values.items():
            idx = text.find(val, cursor)
            if idx == -1:
                # Try from the beginning (values may repeat)
                idx = text.find(val)
            if idx == -1:
                continue
            entities.append({
                "start": idx,
                "end": idx + len(val),
                "entity": ent,
                "value": val,
            })
            cursor = idx + len(val)
        entities.sort(key=lambda x: x["start"])
        dataset.append({"text": text, "entities": entities})

    if attempts >= max_attempts:
        missing = [e for e, c in counts.items() if c < min_per_entity]
        if missing:
            print(f"Warning: could not satisfy min_per_entity for {missing}")
    return dataset


def save_dataset(dataset: List[Dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)


def load_dataset(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)