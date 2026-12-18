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
from .format_adapter import to_lab1_spans
from .anon import anon
from .masking import mask_text
from .semantic_eval import evaluate_semantic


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
        combined=not args.synthetic_only,
        factrueval_path=args.factrueval_path,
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


def cmd_anonymize(args):
    spans = None
    if args.spans:
        spans = json.loads(args.spans)
    if spans is not None:
        text, out_spans = anon(args.text, spans, seed=args.seed)
    else:
        tokenizer = load_tokenizer()
        model = ModelNER(args.model_path, tokenizer)
        extractor = PIIExtractor(model)
        extracted = extractor.extract(args.text)
        text, out_spans = anon(args.text, extracted, seed=args.seed)
    print("Anonymized text:")
    print(text)
    print("PII spans (Lab 1 format):")
    print(json.dumps(out_spans, ensure_ascii=False))
    if args.masked:
        print("Masked text:")
        if spans is not None:
            print(mask_text(args.text, spans))
        else:
            print(mask_text(args.text, to_lab1_spans(extracted)))


def cmd_evaluate_semantic(args):
    from .synthetic_data import load_dataset
    from .dataset import load_or_generate_dataset
    if args.dataset:
        dataset = load_dataset(args.dataset)
    else:
        dataset = load_or_generate_dataset(
            num_texts=args.num_texts,
            min_per_entity=args.min_per_entity,
            seed=args.seed,
            cache_path=args.cache_dataset,
            combined=not args.synthetic_only,
            factrueval_path=args.factrueval_path,
        )
    result = evaluate_semantic(
        dataset,
        seed=args.seed,
        model_type=args.model_type,
        num_layers=args.num_layers,
        device=args.device,
        batch_size=args.batch_size,
    )
    for method in ("synonymic", "masking"):
        m = result[method]
        print(
            f"{method}: P={m['precision']['mean']:.4f} "
            f"R={m['recall']['mean']:.4f} F1={m['f1']['mean']:.4f}"
        )
    if args.output_report:
        with open(args.output_report, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Semantic report saved to {args.output_report}")


def main():
    parser = argparse.ArgumentParser(description="Coursework PII recognition CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("evaluate", help="Evaluate model on the combined dataset")
    ev.add_argument("--num-texts", type=int, default=200)
    ev.add_argument("--min-per-entity", type=int, default=50)
    ev.add_argument("--seed", type=int, default=42)
    ev.add_argument("--model-path", type=str, required=True)
    ev.add_argument("--output-report", type=str, default=None)
    ev.add_argument("--cache-dataset", type=str, default=None)
    ev.add_argument("--factrueval-path", type=str, default="factRuEval-2016-master")
    ev.add_argument("--synthetic-only", action="store_true",
                    help="Use only synthetic texts instead of FactRuEval + synthetic")
    ev.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser("predict", help="Predict PII for a single text")
    pr.add_argument("--text", type=str, required=True)
    pr.add_argument("--model-path", type=str, required=True)
    pr.set_defaults(func=cmd_predict)

    an = sub.add_parser("anonymize", help="Anonymize a single text")
    an.add_argument("--text", type=str, required=True)
    an.add_argument("--model-path", type=str, default="./res_model_base")
    an.add_argument("--spans", type=str, default=None,
                    help="Optional JSON list of [label,start,end] spans")
    an.add_argument("--seed", type=int, default=None)
    an.add_argument("--masked", action="store_true", help="Also print masked text")
    an.set_defaults(func=cmd_anonymize)

    se = sub.add_parser("evaluate-semantic", help="Evaluate semantic preservation with BERTScore")
    se.add_argument("--dataset", type=str, default=None)
    se.add_argument("--num-texts", type=int, default=200)
    se.add_argument("--min-per-entity", type=int, default=50)
    se.add_argument("--seed", type=int, default=42)
    se.add_argument("--cache-dataset", type=str, default=None)
    se.add_argument("--model-type", type=str, default="DeepPavlov/rubert-base-cased")
    se.add_argument("--num-layers", type=int, default=9)
    se.add_argument("--device", type=str, default="cpu")
    se.add_argument("--batch-size", type=int, default=16)
    se.add_argument("--output-report", type=str, default=None)
    se.add_argument("--factrueval-path", type=str, default="factRuEval-2016-master")
    se.add_argument("--synthetic-only", action="store_true")
    se.set_defaults(func=cmd_evaluate_semantic)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()