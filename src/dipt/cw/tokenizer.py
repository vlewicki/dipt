"""
Tokenizer module for loading the BERT tokenizer.
"""
from transformers import AutoTokenizer

def load_tokenizer(model_name_or_path: str = "DeepPavlov/rubert-base-cased") -> AutoTokenizer:
    """
    Load the tokenizer for the given model name or path.
    """
    return AutoTokenizer.from_pretrained(model_name_or_path)