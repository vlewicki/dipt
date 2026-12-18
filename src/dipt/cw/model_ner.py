"""
NER model wrapper for token classification.

NOTE: The model must be fine-tuned with the label set defined in this package
(`ID2LABEL`). Loading a model trained with a different label set (e.g. from
lab1 with PATRONYMIC/EMAIL) will produce incorrect labels.
"""
import torch
from transformers import AutoModelForTokenClassification
from . import ID2LABEL, O_LABEL

class ModelNER:
    """
    Wrapper around a fine-tuned BERT model for token classification.

    Returns word-level BIO labels aligned with whitespace tokenization of the
    input text.
    """
    def __init__(self, model_path: str, tokenizer, device: str | None = None,
                 id2label: dict | None = None):
        self.tokenizer = tokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.id2label = id2label or ID2LABEL
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> list[tuple[str, str]]:
        """
        Predict word-level BIO labels for the given text.

        Returns:
            List of (word, label) tuples, one per whitespace-separated word.
        """
        words = text.split()
        if not words:
            return []
        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        word_ids = encoding.word_ids()
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        preds = torch.argmax(outputs.logits, dim=-1).squeeze().cpu().numpy()
        word_labels: dict[int, str] = {}
        for idx, word_id in enumerate(word_ids):
            if word_id is None:
                continue
            if word_id not in word_labels:
                word_labels[word_id] = self.id2label.get(int(preds[idx]), O_LABEL)
        labels = [word_labels.get(i, O_LABEL) for i in range(len(words))]
        return list(zip(words, labels))