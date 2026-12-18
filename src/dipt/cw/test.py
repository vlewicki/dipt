"""
Span-level (entity-level) evaluation metrics.

Each gold entity is counted as a TP only if the predicted spans contain an
entity with exactly the same (start, end, entity). The B/I distinction is
therefore not used as a scoring unit — only the resulting spans matter.
"""
from collections import defaultdict
from typing import List, Dict
from . import ENTITY_TYPES


def _span_set(spans: List[Dict]) -> set[tuple[int, int, str]]:
    return {(s["start"], s["end"], s["entity"]) for s in spans}


def evaluate(gold_dataset: List[Dict],
             pred_spans_list: List[List[Dict]]) -> Dict:
    """
    Compute span-level P/R/F1 per entity type and overall.

    Args:
        gold_dataset: list of {text, entities}.
        pred_spans_list: predicted spans for each text.

    Returns:
        {
          "per_entity": {ent: {precision, recall, f1, support, tp, fp, fn}},
          "weighted_f1": float,
          "macro_f1": float,
          "total_support": int,
        }
    """
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for item, pred_spans in zip(gold_dataset, pred_spans_list):
        gold = _span_set(item["entities"])
        pred = _span_set(pred_spans)
        for g in gold:
            if g in pred:
                tp[g[2]] += 1
            else:
                fn[g[2]] += 1
        for p in pred:
            if p not in gold:
                fp[p[2]] += 1

    per_entity = {}
    for ent in ENTITY_TYPES:
        t, f, n = tp[ent], fp[ent], fn[ent]
        precision = t / (t + f) if (t + f) > 0 else 0.0
        recall = t / (t + n) if (t + n) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_entity[ent] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": t + n,
            "tp": t, "fp": f, "fn": n,
        }

    total_support = sum(r["support"] for r in per_entity.values())
    weighted_f1 = (
        sum(r["f1"] * r["support"] for r in per_entity.values()) / total_support
        if total_support else 0.0
    )
    macro_f1 = sum(r["f1"] for r in per_entity.values()) / len(per_entity) if per_entity else 0.0

    return {
        "per_entity": per_entity,
        "weighted_f1": weighted_f1,
        "macro_f1": macro_f1,
        "total_support": total_support,
    }