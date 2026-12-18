"""FactRuEval-2016 loading and construction of the combined test dataset.

The combined dataset follows the coursework requirement:

* paragraphs with SURNAME / NAME annotations are taken from the FactRuEval-2016
  test split (the same 80/10/10 split used to train the NER model, so there is
  no train/test leakage);
* synthetic texts add the eight structured attributes missing from FactRuEval
  until every attribute has at least ``min_per_entity`` instances;
* each item is annotated with the BIO scheme (word-level ``tokens`` / ``bio``
  and an optional tokenizer-level encoding for training).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

DEFAULT_FACTRUEVAL_PATH = "factRuEval-2016-master"
SELECTED_TYPES = ("SURNAME", "NAME")
# Paragraph splitter preserving single newlines inside a paragraph.
PARAGRAPH_RE = re.compile(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*")

STRUCTURED_ENTITY_TYPES = [
    "INN",
    "PASSPORT",
    "BANK_CARD",
    "SNILS",
    "URL",
    "PHONE",
    "MARRIAGE_CERT",
    "CADASTRAL_NUMBER",
]


def _is_boundary(text: str, start: int, end: int) -> bool:
    """True when a span does not cut a word in the middle."""
    if start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
        return False
    if end < len(text) and (text[end].isalnum() or text[end] == "_"):
        return False
    return True


def _factru_split_ids(path: str, split: str, seed: int) -> tuple[list, list[int]]:
    from corus import load_factru
    import numpy as np
    from datasets import Dataset

    records = list(load_factru(path))
    ds = Dataset.from_dict({"idx": list(range(len(records)))})
    gen = np.random.default_rng(seed)
    dsd = ds.train_test_split(test_size=0.2, generator=gen)
    tmp = dsd["test"].train_test_split(test_size=0.5, generator=gen)
    if split == "train":
        ids = [int(x) for x in dsd["train"]["idx"]]
    elif split == "valid":
        ids = [int(x) for x in tmp["train"]["idx"]]
    elif split == "test":
        ids = [int(x) for x in tmp["test"]["idx"]]
    else:
        raise ValueError(f"Unknown split: {split}")
    return records, ids


def load_factrueval_paragraphs(
    split: str = "test",
    path: str = DEFAULT_FACTRUEVAL_PATH,
    seed: int = 42,
) -> List[Dict]:
    """Return FactRuEval paragraphs with SURNAME / NAME spans."""
    records, ids = _factru_split_ids(path, split, seed)
    dataset: List[Dict] = []
    for idx in ids:
        rec = records[idx]
        for m in PARAGRAPH_RE.finditer(rec.text):
            text = m.group(0)
            found: dict[tuple[int, int, str], str] = {}
            for obj in rec.objects:
                for span in obj.spans:
                    if span.type.upper() not in SELECTED_TYPES:
                        continue
                    if span.start < m.start() or span.stop > m.end():
                        continue
                    start = span.start - m.start()
                    end = span.stop - m.start()
                    if not _is_boundary(text, start, end):
                        # Drop spans that cut through a word (rare in FactRuEval)
                        continue
                    found[(start, end, span.type.upper())] = text[start:end]
            if not found:
                continue
            entities = [
                {"start": s, "end": e, "entity": t, "value": v}
                for (s, e, t), v in sorted(found.items())
            ]
            dataset.append({"text": text, "entities": entities})
    return dataset


def _token_offsets(text: str) -> list[tuple[int, int]]:
    offsets = []
    cursor = 0
    for word in text.split():
        idx = text.find(word, cursor)
        if idx == -1:
            idx = text.find(word)
            if idx == -1:
                continue
        offsets.append((idx, idx + len(word)))
        cursor = idx + len(word)
    return offsets


def build_bio_labels(text: str, entities: Sequence[Dict]) -> List[str]:
    """Build word-level BIO labels for whitespace-separated words.

    Every token receives at most one attribute (the outermost span that covers
    it); overlapping spans are resolved in favour of the leftmost / longest.
    """
    offsets = _token_offsets(text)
    labels = ["O"] * len(offsets)
    ordered = sorted(entities, key=lambda e: (e["start"], -(e["end"] - e["start"])))
    used = [False] * len(offsets)
    for ent in ordered:
        start, end = ent["start"], ent["end"]
        label = ent["entity"]
        covered = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
        if not covered or any(used[i] for i in covered):
            continue
        for pos, i in enumerate(covered):
            labels[i] = f"{'B' if pos == 0 else 'I'}-{label}"
            used[i] = True
    return labels


def annotate_bio(dataset: List[Dict]) -> List[Dict]:
    """Add ``tokens`` and ``bio`` fields to every dataset item."""
    result = []
    for item in dataset:
        text = item["text"]
        tokens = text.split()
        bio = build_bio_labels(text, item["entities"])
        if len(bio) != len(tokens):  # defensive: text.find alignment failed
            tokens = [text[a:b] for a, b in _token_offsets(text)]
        result.append({**item, "tokens": tokens, "bio": bio})
    return result


def build_combined_dataset(
    num_texts: int = 100,
    min_per_entity: int = 50,
    seed: int = 42,
    factrueval_path: str = DEFAULT_FACTRUEVAL_PATH,
    factrueval_split: str = "test",
) -> List[Dict]:
    """Combine FactRuEval paragraphs with synthetic structured-PII texts.

    The resulting dataset has at least ``num_texts`` texts and at least
    ``min_per_entity`` instances of each of the 10 attributes, with BIO markup.
    """
    from .synthetic_data import generate_dataset

    factru = load_factrueval_paragraphs(
        split=factrueval_split, path=factrueval_path, seed=seed
    )
    synthetic = generate_dataset(
        num_texts=num_texts,
        min_per_entity=min_per_entity,
        seed=seed,
        entity_types=STRUCTURED_ENTITY_TYPES,
    )
    combined = factru + synthetic
    combined = annotate_bio(combined)
    return combined


def encode_dataset_for_training(dataset: List[Dict], tokenizer, max_len: int = 512):
    """Encode BIO-annotated dataset for token classification training.

    Returns a dict compatible with ``datasets.Dataset.from_dict``. Labels use
    the standard convention: -100 for special tokens and for continuation
    subwords, the BIO tag otherwise (first subword of each word carries the
    word-level tag from the ``bio`` field).
    """
    from . import O_LABEL, LABEL2ID

    result = {
        "input_ids": [],
        "attention_mask": [],
        "labels": [],
    }
    for item in dataset:
        text = item["text"]
        words = item.get("tokens") or text.split()
        bio = item.get("bio") or build_bio_labels(text, item["entities"])
        encoding = tokenizer(
            words,
            is_split_into_words=True,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_len,
        )
        word_ids = encoding.word_ids()
        labels: list[int] = []
        seen: set[int] = set()
        for i, word_id in enumerate(word_ids):
            if word_id is None:
                labels.append(-100)
            elif word_id in seen:
                labels.append(-100)
            else:
                seen.add(word_id)
                tag = bio[word_id] if word_id < len(bio) else O_LABEL
                labels.append(LABEL2ID.get(tag, 0))
        result["input_ids"].append(encoding["input_ids"])
        result["attention_mask"].append(encoding["attention_mask"])
        result["labels"].append(labels)
    return result
