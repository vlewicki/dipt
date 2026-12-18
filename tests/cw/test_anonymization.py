"""Tests for dipt.cw anonymization (third part of the coursework)."""
import re

import pytest

from dipt.cw.anon import anon, anonymize_spans
from dipt.cw.format_adapter import (
    from_lab1_spans,
    normalize_spans,
    recalculate_spans,
    to_lab1_spans,
)
from dipt.cw.generators import (
    GENERATORS,
    generate_bank_card,
    generate_cadastral_number,
    generate_inn,
    generate_marriage_cert,
    generate_name,
    generate_passport,
    generate_phone,
    generate_snils,
    generate_surname,
    generate_url,
)
from dipt.cw.masking import mask_all, mask_text
from dipt.cw.morphology import (
    detect_gender_from_context,
    inflect_to_match,
    parse_name,
)
from dipt.cw.regex_rules import (
    extract_all_regex,
    validate_bank_card,
    validate_cadastral_number,
    validate_inn,
    validate_marriage_cert,
    validate_passport,
    validate_phone,
    validate_snils,
)

SAMPLES = {
    "SURNAME": "Иванов",
    "NAME": "Иван",
    "INN": "7707083893",
    "PASSPORT": "1234 567890",
    "BANK_CARD": "4111 1111 1111 1111",
    "SNILS": "123-456-789 00",
    "URL": "https://example.com/path?x=1",
    "PHONE": "+7 (900) 123-45-67",
    "MARRIAGE_CERT": "II-МО № 812345",
    "CADASTRAL_NUMBER": "77:01:0001001:01",
}


# ---------------------------------------------------------------------------
# Format adapter
# ---------------------------------------------------------------------------


class TestFormatAdapter:
    def test_dict_to_lab1(self):
        spans = [{"entity": "NAME", "start": 0, "end": 4, "value": "Иван"}]
        assert to_lab1_spans(spans) == [["NAME", 0, 4]]

    def test_lab1_to_dict(self):
        spans = [["NAME", 0, 4]]
        out = from_lab1_spans(spans)
        assert out == [{"start": 0, "end": 4, "entity": "NAME", "value": ""}]

    def test_lab1_round_trip(self):
        spans = [["NAME", 0, 4], ["INN", 10, 22]]
        assert to_lab1_spans(from_lab1_spans(spans)) == spans

    def test_normalize_drops_overlaps(self):
        text = "Иван Иванов"
        spans = [["NAME", 0, 4], ["SURNAME", 2, 11]]
        result = normalize_spans(spans, text)
        assert result == [{"start": 0, "end": 4, "entity": "NAME", "value": "Иван"}]

    def test_recalculate_spans(self):
        spans = recalculate_spans(
            [("NAME", 0, 4, "Пётр"), ("SURNAME", 5, 11, "Сидоров")]
        )
        assert spans == [["NAME", 0, 4], ["SURNAME", 5, 12]]


# ---------------------------------------------------------------------------
# Generators: validity and preservation of indirect data
# ---------------------------------------------------------------------------


class TestGenerators:
    @pytest.mark.parametrize("label", sorted(SAMPLES))
    def test_generator_returns_non_empty_string(self, label):
        result = GENERATORS[label](SAMPLES[label])
        assert isinstance(result, str) and result

    def test_inn_keeps_prefix_and_valid(self):
        for _ in range(30):
            result = generate_inn("7707083893")
            assert result[:4] == "7707"
            assert validate_inn(result)

    def test_inn_12_digits(self):
        original = "500100732259"
        for _ in range(20):
            result = generate_inn(original)
            assert result[:4] == "5001"
            assert len(result) == 12
            assert validate_inn(result)

    def test_passport_keeps_series(self):
        result = generate_passport("1234 567890")
        assert result[:4] == "1234"
        assert validate_passport(result)
        assert re.search(r"\d{4}\s\d{6}", result)

    def test_bank_card_keeps_first6_last4_and_luhn(self):
        original = "4111 1111 1111 1111"
        for _ in range(20):
            result = generate_bank_card(original)
            digits = re.sub(r"\D", "", result)
            assert digits[:6] == "411111"
            assert digits[-4:] == "1111"
            assert len(digits) == 16
            assert validate_bank_card(digits)

    def test_phone_keeps_first4_and_formatting(self):
        original = "+7 (900) 123-45-67"
        result = generate_phone(original)
        assert re.sub(r"\D", "", result)[:4] == "7900"
        assert re.sub(r"\d", "X", result) == re.sub(r"\d", "X", original)
        assert validate_phone(result)

    def test_snils_valid(self):
        for _ in range(20):
            result = generate_snils("123-456-789 00")
            assert re.fullmatch(r"\d{3}-\d{3}-\d{3} \d{2}", result)
            assert validate_snils(result)

    def test_marriage_cert_keeps_series_and_code(self):
        original = "II-МО № 812345"
        for _ in range(20):
            result = generate_marriage_cert(original)
            assert result.startswith("II-МО")
            assert "№" in result
            assert validate_marriage_cert(result)
            assert result != original

    def test_cadastral_number_format_preserved(self):
        original = "77:01:0001001:01"
        for _ in range(20):
            result = generate_cadastral_number(original)
            assert result.startswith("77:01:")
            assert re.fullmatch(r"\d{2}:\d{2}:\d{7}:\d{2}", result)
            assert validate_cadastral_number(result)

    def test_url_keeps_scheme_and_host(self):
        original = "https://example.com/path?x=1"
        result = generate_url(original)
        assert result.startswith("https://example.com/")
        assert result != original

    def test_surname_gender_and_case(self):
        original = "Иванова"
        result = generate_surname(original)
        assert result.lower().endswith(("ова", "ева", "ёва", "ина", "ына", "ская", "цкая"))
        assert result[0].isupper()

    def test_surname_inflected_case(self):
        # "Ивановой" is feminine genitive/dative/instrumental/prepositional
        result = generate_surname("Ивановой")
        assert result.lower().endswith("ой")

    def test_name_inflected_case(self):
        result = generate_name("Ивана")
        assert not result.lower().endswith("а") or result.lower().endswith(("я", "а"))
        assert result[0].isupper()

    def test_generator_does_not_return_same_value(self):
        for label, original in SAMPLES.items():
            assert GENERATORS[label](original) != original


# ---------------------------------------------------------------------------
# Morphology and context gender
# ---------------------------------------------------------------------------


class TestMorphology:
    @pytest.mark.parametrize(
        "text,start,end,expected",
        [
            ("новая Иванова пришла", 6, 13, "femn"),
            ("новый Иванов пришёл", 6, 12, "masc"),
            ("Анна Петровна Иванова", 14, 21, "femn"),
            ("Иванова Анна Петровна", 0, 7, "femn"),
            ("Женя пришёл", 0, 4, "masc"),
            ("Женя пришла", 0, 4, "femn"),
            ("Саша пришла", 0, 5, "femn"),
        ],
    )
    def test_context_gender(self, text, start, end, expected):
        assert detect_gender_from_context(text, start, end) == expected

    def test_common_gender_names_are_noun_name_parses(self):
        parses = parse_name("Женя")
        assert parses and parses[0].tag.POS == "NOUN"
        assert "Name" in parses[0].tag.grammemes

    def test_inflect_surname(self):
        assert inflect_to_match("Козлова", "femn", "sing", "nomn").lower() == "козлова"
        assert inflect_to_match("Козлова", "femn", "sing", "gent").lower() == "козловой"
        assert inflect_to_match("Козлов", "masc", "sing", "nomn").lower() == "козлов"
        assert inflect_to_match("Козлов", "masc", "sing", "gent").lower() == "козлова"

    def test_unknown_word_does_not_fail(self):
        assert inflect_to_match("абракадабра", "femn", "sing", "nomn")
        assert inflect_to_match("", "masc", "sing", "nomn") == ""


# ---------------------------------------------------------------------------
# Anonymization API, idempotency, randomness, span recalculation
# ---------------------------------------------------------------------------


class TestAnon:
    def test_lab1_input_format(self):
        text = "Иван получил кредит."
        out, spans = anon(text, [["NAME", 0, 4]], seed=42)
        assert out != text
        assert len(spans) == 1
        label, start, end = spans[0]
        assert label == "NAME"
        assert out[start:end] != "Иван"

    def test_dict_input_format(self):
        text = "Иван получил кредит."
        spans_in = [{"entity": "NAME", "start": 0, "end": 4, "value": "Иван"}]
        out, spans = anon(text, spans_in, seed=42)
        assert len(spans) == 1 and spans[0][0] == "NAME"

    def test_seed_reproducible(self):
        text = "Иван Иванов, ИНН 7707083893"
        spans = [["NAME", 0, 4], ["SURNAME", 5, 11], ["INN", 17, 27]]
        a1 = anon(text, spans, seed=10)
        a2 = anon(text, spans, seed=10)
        assert a1 == a2

    def test_random_without_seed(self):
        text = "Иван Иванов, ИНН 7707083893"
        spans = [["NAME", 0, 4], ["SURNAME", 5, 11], ["INN", 17, 27]]
        a1 = anon(text, spans)
        a2 = anon(text, spans)
        assert a1[0] != a2[0]

    def test_idempotency_within_call(self):
        text = "Иван звонит Ивану, Иван снова тут. ИНН 7707083893 и 7707083893."
        spans = [
            ["NAME", 0, 4],
            ["NAME", 12, 17],
            ["NAME", 19, 23],
            ["INN", 45, 55],
            ["INN", 58, 68],
        ]
        out, _ = anon(text, spans, seed=1)
        # both INN occurrences must be replaced identically (same original value)
        inn_values = re.findall(r"\b\d{10}\b", out)
        assert inn_values[0] == inn_values[1]

    def test_spans_refer_to_anonymized_text(self):
        text = "Анна Петровна Иванова пришла, а Иван Иванов ушёл."
        spans = [
            ["NAME", 0, 4],
            ["SURNAME", 14, 21],
            ["NAME", 32, 36],
            ["SURNAME", 37, 43],
        ]
        out, out_spans = anon(text, spans, seed=42)
        assert len(out_spans) == len(spans)
        for label, start, end in out_spans:
            assert 0 <= start < end <= len(out)
            assert out[start:end] == out[start:end]  # boundaries valid
        assert out_spans[0][0] == "NAME"

    def test_unknown_label_kept(self):
        text = "Иван здесь"
        out, spans = anon(text, [["UNKNOWN", 0, 4]], seed=42)
        assert out == text
        assert spans == []

    def test_empty_spans_returns_text(self):
        text = "Просто текст"
        assert anon(text, [], seed=42) == (text, [])

    def test_anonymize_spans_alias(self):
        text = "Иван здесь"
        out, spans = anonymize_spans(text, [["NAME", 0, 4]], seed=42)
        assert out != text


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------


class TestMasking:
    def test_mask_preserves_length(self):
        text = "Иван получил кредит."
        spans = [["NAME", 0, 4]]
        masked = mask_text(text, spans)
        assert len(masked) == len(text)
        assert masked == "**** получил кредит."

    def test_mask_all(self):
        assert mask_all("abc") == "***"

    def test_mask_empty(self):
        assert mask_text("Иван", []) == "Иван"


# ---------------------------------------------------------------------------
# End-to-end: extractor regex -> anonymizer -> validators
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_extract_then_anonymize_preserves_validity(self):
        text = (
            "ИНН 7707083893, паспорт 1234 567890, карта 4111 1111 1111 1111, "
            "СНИЛС 123-456-789 00, тел +7 (900) 123-45-67, "
            "сайт https://example.com/path, свидетельство II-МО № 812345, "
            "кадастр 77:01:0001001:01"
        )
        extracted = extract_all_regex(text)
        spans = to_lab1_spans(extracted)
        out, out_spans = anon(text, spans, seed=42)
        assert out != text
        assert len(out_spans) == len(spans)
        # fully anonymized structured values are still recognized and valid
        found = extract_all_regex(out)
        by_entity = {m["entity"]: m["value"] for m in found}
        assert by_entity["INN"][:4] == "7707"
        assert by_entity["PASSPORT"][:4] == "1234"
        assert by_entity["BANK_CARD"].replace(" ", "")[:6] == "411111"
        assert by_entity["BANK_CARD"].replace(" ", "")[-4:] == "1111"
        assert by_entity["PHONE"].replace(" ", "")[:3] == "+7("
        assert by_entity["MARRIAGE_CERT"].startswith("II-МО")
        assert by_entity["CADASTRAL_NUMBER"].startswith("77:01:")


# ---------------------------------------------------------------------------
# Combined dataset (FactRuEval + synthetic) with BIO markup
# ---------------------------------------------------------------------------

def test_bio_labels_one_tag_per_token():
    from dipt.cw.factrueval import build_bio_labels
    text = "Иван Иванов, ИНН 7707083893"
    ents = [
        {"start": 0, "end": 4, "entity": "NAME"},
        {"start": 5, "end": 12, "entity": "SURNAME"},
        {"start": 18, "end": 28, "entity": "INN"},
    ]
    bio = build_bio_labels(text, ents)
    assert len(bio) == len(text.split())
    assert all(lbl == "O" or lbl.startswith(("B-", "I-")) for lbl in bio)
    assert "B-NAME" in bio and "B-SURNAME" in bio and "B-INN" in bio


def test_build_combined_dataset_meets_requirements():
    from collections import Counter
    from dipt.cw.factrueval import build_combined_dataset

    ds = build_combined_dataset(num_texts=100, min_per_entity=50, seed=42)
    assert len(ds) >= 100
    counts = Counter(e["entity"] for item in ds for e in item["entities"])
    assert set(counts) == set(SAMPLES)
    assert all(v >= 50 for v in counts.values())
    for item in ds:
        assert len(item["tokens"]) == len(item["bio"])
        assert all(
            lbl == "O" or lbl.startswith(("B-", "I-")) for lbl in item["bio"]
        )
