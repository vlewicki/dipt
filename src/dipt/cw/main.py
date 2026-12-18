"""
CLI for coursework PII recognition (KM-2 stage).
"""
import argparse
import json
from .tokenizer import load_tokenizer
from .model_ner import ModelNER
from .extractor import PIIExtractor
from .dataset import load_or_generate_dataset
from .test import evaluate


def cmd_evaluate(args):
    print("Loading tokenizer...")
    tokenizer = load_tokenizer()
    print(f"Loading model from {args.model_path}...")
    model = ModelNER(args.model_path, tokenizer)
    extractor = PIIExtractor(model)

    dataset = load_or_generate_dataset(
        num_texts=args.num_texts,
        min_per_entity=args.min_per_entity,
        seed=args.seed,
        cache_path=args.cache_dataset,
    )
    print(f"Dataset size: {len(dataset)} texts")

    print("Running extraction...")
    pred_spans_list = [extractor.extract(item["text"]) for item in dataset]

    print("Computing span-level metrics...")
    results = evaluate(dataset, pred_spans_list)

    print("\n=== Evaluation Results ===")
    print(f"Weighted avg F1: {results['weighted_f1']:.4f}  "
          f"({'PASS' if results['weighted_f1'] >= 0.85 else 'FAIL'} >= 0.85)")
    print(f"Macro avg F1:    {results['macro_f1']:.4f}  "
          f"({'PASS' if results['macro_f1'] >= 0.80 else 'FAIL'} >= 0.80)")
    print(f"Total gold instances: {results['total_support']}")

    print("\nPer-entity metrics:")
    header = f"{'Entity':<22}{'Precision':>12}{'Recall':>10}{'F1':>10}{'Support':>10}"
    print(header)
    print("-" * len(header))
    for ent, m in results["per_entity"].items():
        print(f"{ent:<22}{m['precision']:>12.4f}{m['recall']:>10.4f}"
              f"{m['f1']:>10.4f}{m['support']:>10}")

    if args.output_report:
        with open(args.output_report, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nFull report saved to {args.output_report}")


def cmd_predict(args):
    print("Loading tokenizer...")
    tokenizer = load_tokenizer()
    model = ModelNER(args.model_path, tokenizer)
    extractor = PIIExtractor(model)
    spans = extractor.extract(args.text)
    print("\nExtracted PII:")
    if not spans:
        print("  (none)")
        return
    for span in spans:
        print(f"  {span['entity']:<20} {span['value']}")


def main():
    parser = argparse.ArgumentParser(description="Coursework PII recognition CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("evaluate", help="Evaluate model on synthetic dataset")
    ev.add_argument("--num-texts", type=int, default=200)
    ev.add_argument("--min-per-entity", type=int, default=50)
    ev.add_argument("--seed", type=int, default=42)
    ev.add_argument("--model-path", type=str, required=True)
    ev.add_argument("--output-report", type=str, default=None)
    ev.add_argument("--cache-dataset", type=str, default=None)
    ev.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser("predict", help="Predict PII for a single text")
    pr.add_argument("--text", type=str, required=True)
    pr.add_argument("--model-path", type=str, required=True)
    pr.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()