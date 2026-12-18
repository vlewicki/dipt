"""
Dataset utilities: load from cache or build the combined dataset on the fly.
"""
import os
from typing import List, Dict, Optional
from .synthetic_data import generate_dataset, save_dataset, load_dataset


def load_or_generate_dataset(num_texts: int = 200,
                             min_per_entity: int = 50,
                             seed: int = 42,
                             cache_path: Optional[str] = None,
                             combined: bool = True,
                             factrueval_path: str = "factRuEval-2016-master",
                             factrueval_split: str = "test") -> List[Dict]:
    """
    Load dataset from cache if it exists, otherwise build and save.

    By default the combined dataset is built: FactRuEval-2016 paragraphs
    (SURNAME/NAME) plus synthetic texts for the remaining structured
    attributes, annotated with the BIO scheme.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"Loading dataset from {cache_path}")
        return load_dataset(cache_path)
    if combined:
        from .factrueval import build_combined_dataset
        if not os.path.isdir(factrueval_path):
            print(f"FactRuEval not found at {factrueval_path}; "
                  "falling back to synthetic dataset")
            combined = False
        else:
            print("Building combined dataset (FactRuEval + synthetic)...")
            dataset = build_combined_dataset(
                num_texts=num_texts,
                min_per_entity=min_per_entity,
                seed=seed,
                factrueval_path=factrueval_path,
                factrueval_split=factrueval_split,
            )
    if not combined:
        print("Generating synthetic dataset...")
        dataset = generate_dataset(num_texts, min_per_entity, seed)
    if cache_path:
        save_dataset(dataset, cache_path)
        print(f"Dataset saved to {cache_path}")
    return dataset