"""
Hybrid PII extractor combining regex rules and NER model.

Regex matches are authoritative for structured attributes. The model provides
labels for names and any other non-structured entities. Label assignment is
performed at the character level so that punctuation adjacent to structured
values does not break span boundaries.
"""
from typing import List, Dict
from . import O_LABEL
from .model_ner import ModelNER
from .regex_rules import extract_all_regex

# Characters we tolerate at word boundaries of model-predicted entities
_TRIM_PUNCT = set(".,;:!?)]}\"'«»„“")


class PIIExtractor:
    """
    Extracts PII spans from text using regex for structured attributes
    and a fine-tuned BERT model for names.
    """
    def __init__(self, model_ner: ModelNER):
        self.model_ner = model_ner

    def extract(self, text: str) -> List[Dict]:
        """
        Extract PII spans.

        Returns list of dicts: {start, end, entity, value}.
        """
        # 1) Character-level entity map from regex
        char_entity: list[str | None] = [None] * len(text)
        for m in extract_all_regex(text):
            for p in range(m["start"], m["end"]):
                char_entity[p] = m["entity"]

        # 2) Model predictions on whitespace words
        word_predictions = self.model_ner.predict(text)  # list[(word, label)]

        # 3) Build word list with positions
        words = []
        cursor = 0
        for word in text.split():
            idx = text.find(word, cursor)
            if idx == -1:
                continue
            words.append({"word": word, "start": idx, "end": idx + len(word), "label": O_LABEL})
            cursor = idx + len(word)

        # 4) Assign word labels: regex wins, model fallback
        for i, w in enumerate(words):
            entity = None
            for pos in range(w["start"], w["end"]):
                if char_entity[pos] is not None:
                    entity = char_entity[pos]
                    break
            if entity is not None:
                is_start = (w["start"] == 0) or (char_entity[w["start"] - 1] != entity)
                w["label"] = f"{'B' if is_start else 'I'}-{entity}"
            elif i < len(word_predictions):
                w["label"] = word_predictions[i][1]

        # 5) Convert word labels to spans with boundary trimming
        spans: list[dict] = []
        i = 0
        while i < len(words):
            label = words[i]["label"]
            if label == O_LABEL:
                i += 1
                continue
            try:
                prefix, entity = label.split("-", 1)
            except ValueError:
                i += 1
                continue
            if prefix != "B":
                i += 1
                continue
            j = i + 1
            while j < len(words) and words[j]["label"] == f"I-{entity}":
                j += 1

            span_start = words[i]["start"]
            span_end = words[j - 1]["end"]

            # Trim using char_entity if the entity has known char positions
            entity_positions = [p for p in range(span_start, span_end)
                                if char_entity[p] == entity]
            if entity_positions:
                span_start = entity_positions[0]
                span_end = entity_positions[-1] + 1
            else:
                # Model-predicted entity: trim trailing punctuation
                while span_end > span_start and text[span_end - 1] in _TRIM_PUNCT:
                    span_end -= 1

            if span_end > span_start:
                spans.append({
                    "start": span_start,
                    "end": span_end,
                    "entity": entity,
                    "value": text[span_start:span_end],
                })
            i = j

        return spans