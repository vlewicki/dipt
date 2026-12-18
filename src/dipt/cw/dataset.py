"""
Dataset utilities: load from cache or generate on the fly.
"""
import os
from typing import List, Dict, Optional
from .synthetic_data import generate_dataset, save_dataset, load_dataset


def load_or_generate_dataset(num_texts: int = 200,
                             min_per_entity: int = 50,
                             seed: int = 42,
                             cache_path: Optional[str] = None) -> List[Dict]:
    """
    Load dataset from cache if it exists, otherwise generate and save.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"Loading dataset from {cache_path}")
        return load_dataset(cache_path)
    print("Generating synthetic dataset...")
    dataset = generate_dataset(num_texts, min_per_entity, seed)
    if cache_path:
        save_dataset(dataset, cache_path)
        print(f"Dataset saved to {cache_path}")
    return dataset