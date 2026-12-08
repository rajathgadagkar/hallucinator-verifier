"""Run the built-in 60-example benchmark and print metrics + latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hallucination_verifier import Detector, DetectorConfig
from hallucination_verifier.metrics import best_threshold, classification_report

DATASET = Path(__file__).parent / "dataset.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate hallucination_verifier on the built-in benchmark.")
    parser.add_argument("--backend", default="lexical", help="Backend: lexical, transformer, llm, ensemble")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    det = Detector(DetectorConfig(backend=args.backend, threshold=args.threshold))
    rows = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]

    t0 = time.perf_counter()
    y_true: list[int] = []
    scores: list[float] = []
    by_cat: dict[str, list[tuple[int, float]]] = {}
    errors: list[dict[str, object]] = []

    for row in rows:
        report = det.detect(row["text"], context=row["context"])
        y = int(row["label"])
        y_true.append(y)
        scores.append(report.score)
        by_cat.setdefault(row["category"], []).append((y, report.score))
        if int(report.score >= args.threshold) != y:
            errors.append(
                {"id": row["id"], "category": row["category"], "label": y, "score": round(report.score, 3)}
            )

    elapsed = time.perf_counter() - t0
    summary = classification_report(y_true, scores, threshold=args.threshold)
    best_t, best_f = best_threshold(y_true, scores)
    summary["best_threshold"] = round(best_t, 4)
    summary["best_f1"] = round(best_f, 4)
    summary["latency_ms_per_example"] = round(elapsed * 1000 / len(rows), 2)
    summary["errors"] = errors
    summary["categories"] = {
        cat: {
            "n": len(items),
            "accuracy": round(sum(int((s >= args.threshold) == y) for y, s in items) / len(items), 4),
        }
        for cat, items in sorted(by_cat.items())
    }

    if args.as_json:
        print(json.dumps(summary, indent=2))
        return 0

    print(f"hallucination-verifier benchmark ({len(rows)} examples, backend={det.backend.name})")
    print(
        f"Accuracy:  {summary['accuracy']:.1%}\n"
        f"Precision: {summary['precision']:.1%}\n"
        f"Recall:    {summary['recall']:.1%}\n"
        f"F1:        {summary['f1']:.1%} (best {summary['best_f1']:.1%} @ {summary['best_threshold']:.2f})\n"
        f"AUROC:     {summary['auroc']:.3f}\n"
        f"Latency:   {summary['latency_ms_per_example']:.2f} ms/example\n"
    )
    print("Per-category accuracy:")
    for cat, stats in summary["categories"].items():
        print(f"  {cat:<22} {stats['accuracy']:.1%} (n={stats['n']})")
    if errors:
        print(f"\nMisclassified ({len(errors)}):")
        for e in errors:
            print(f"  {e['id']} [{e['category']}] label={e['label']} score={e['score']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
