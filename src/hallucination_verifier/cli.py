"""Command-line interface for hallucination_verifier.

Subcommands
-----------
``check``       Verify a response against context, sources, samples or evidence.
``batch``       Score a JSONL file of ``{text, context?, samples?, sources?, evidence?}`` rows.
``eval``        Evaluate the detector on a labelled JSONL benchmark and print metrics.
``calibrate``   Fit a Platt or isotonic calibrator on a labelled JSONL file.
``serve``       Start the FastAPI REST server & web playground (requires ``[server]``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from hallucination_verifier import __version__
from hallucination_verifier.calibration import fit_calibrator
from hallucination_verifier.detector import Detector, DetectorConfig
from hallucination_verifier.metrics import best_threshold, classification_report
from hallucination_verifier.types import DetectionReport


def _read_arg(value: str | None) -> str | None:
    """Read literal text, or file contents if prefixed with ``@``."""
    if value is None:
        return None
    if value == "-":
        return sys.stdin.read()
    if value.startswith("@"):
        return Path(value[1:]).read_text(encoding="utf-8")
    return value


def _read_many(values: list[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    for v in values:
        text = _read_arg(v)
        if text is not None:
            out.append(text)
    return out


def _build_detector(args: argparse.Namespace) -> Detector:
    cfg = DetectorConfig.from_file(args.config) if getattr(args, "config", None) else DetectorConfig()
    overrides: dict[str, Any] = {}
    for attr in ("backend", "threshold", "aggregation", "calibration", "top_k", "extractor"):
        val = getattr(args, attr, None)
        if val is not None:
            overrides[attr] = val
    if getattr(args, "no_fact_checks", False):
        overrides["fact_checks"] = False
    if getattr(args, "coverage", False):
        overrides["compute_coverage"] = True
    return Detector(config=cfg, **overrides)


def _format_report(report: DetectionReport, fmt: str, color: bool = False) -> str:
    if fmt == "json":
        return report.to_json()
    if fmt == "markdown":
        return report.to_markdown()
    if fmt == "html":
        return report.to_html()
    return report.to_text(color=color)


def _cmd_check(args: argparse.Namespace) -> int:
    text = _read_arg(args.text)
    if not text:
        print("error: empty input text", file=sys.stderr)
        return 2
    det = _build_detector(args)
    report = det.detect(
        text=text,
        context=_read_many(args.context) or None,
        sources=_read_many(args.source) or None,
        samples=_read_many(args.sample) or None,
        evidence=_read_many(args.evidence) or None,
    )
    rendered = _format_report(report, args.format, color=sys.stdout.isatty() and not args.no_color)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    if args.fail_on_hallucination and report.is_hallucinated:
        return 1
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    from contextlib import ExitStack

    det = _build_detector(args)
    in_path = Path(args.input)
    flagged = 0
    total = 0
    with ExitStack() as stack:
        out_stream = (
            stack.enter_context(Path(args.output).open("w", encoding="utf-8")) if args.output else sys.stdout
        )
        for line in in_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            report = det.detect(
                text=row["text"],
                context=row.get("context"),
                samples=row.get("samples"),
                sources=row.get("sources"),
                evidence=row.get("evidence"),
            )
            record = report.to_dict()
            if "id" in row:
                record["id"] = row["id"]
            out_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            total += 1
            flagged += int(report.is_hallucinated)
    print(f"processed {total} items ({flagged} flagged)", file=sys.stderr)
    return 1 if (args.fail_on_hallucination and flagged > 0) else 0


def _load_eval_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        data: list[dict[str, Any]] = json.loads(text)
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _cmd_eval(args: argparse.Namespace) -> int:
    det = _build_detector(args)
    rows = _load_eval_rows(Path(args.dataset))
    y_true: list[int] = []
    scores: list[float] = []
    by_cat: dict[str, tuple[list[int], list[float]]] = {}
    for row in rows:
        report = det.detect(
            text=row["text"],
            context=row.get("context"),
            samples=row.get("samples"),
            sources=row.get("sources"),
            evidence=row.get("evidence"),
        )
        label = int(row["label"])
        y_true.append(label)
        scores.append(report.score)
        cat = str(row.get("category", "default"))
        by_cat.setdefault(cat, ([], []))
        by_cat[cat][0].append(label)
        by_cat[cat][1].append(report.score)
    summary = classification_report(y_true, scores, threshold=det.config.threshold)
    best_t, best_f = best_threshold(y_true, scores)
    summary["best_threshold"] = round(best_t, 4)
    summary["best_f1"] = round(best_f, 4)
    summary["backend"] = det.backend.name
    if len(by_cat) > 1:
        summary["categories"] = {
            cat: {
                "n": len(yt),
                "accuracy": round(sum(int((s >= det.config.threshold) == y) for y, s in zip(yt, sc)) / len(yt), 4),
            }
            for cat, (yt, sc) in sorted(by_cat.items())
        }
    if args.format == "json":
        print(json.dumps(summary, indent=2))
    else:
        print(f"Dataset: {args.dataset} ({summary['n']} examples) | backend={summary['backend']}")
        print(
            f"Accuracy={summary['accuracy']:.1%}  Precision={summary['precision']:.1%}  "
            f"Recall={summary['recall']:.1%}  F1={summary['f1']:.1%}  "
            f"AUROC={summary['auroc']:.3f}  ECE={summary['ece']:.3f}"
        )
        print(f"Best F1={summary['best_f1']:.1%} at threshold={summary['best_threshold']:.3f}")
        if "categories" in summary:
            print("\nBy category:")
            for cat, stats in summary["categories"].items():
                print(f"  {cat:<20} n={stats['n']:<3} acc={stats['accuracy']:.1%}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    det = _build_detector(args)
    rows = _load_eval_rows(Path(args.dataset))
    scores: list[float] = []
    labels: list[int] = []
    for row in rows:
        report = det.detect(
            text=row["text"],
            context=row.get("context"),
            samples=row.get("samples"),
            sources=row.get("sources"),
        )
        scores.append(report.score)
        labels.append(int(row["label"]))
    cal = fit_calibrator(scores, labels, method=args.method)
    cal.save(args.output)
    print(f"Saved {args.method} calibrator fitted on {len(rows)} examples -> {args.output}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from hallucination_verifier.server import run_server

    run_server(host=args.host, port=args.port, backend=args.backend)
    return 0


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="Path to a JSON or TOML config file")
    p.add_argument("--backend", help="NLI backend: lexical, transformer, llm, ensemble")
    p.add_argument("--extractor", choices=["rules", "llm"], help="Claim extractor")
    p.add_argument("--threshold", type=float, help="Hallucination score threshold (default 0.5)")
    p.add_argument("--aggregation", choices=["mean", "max", "mean_max", "noisy_or", "fraction"])
    p.add_argument("--top-k", dest="top_k", type=int, help="Evidence passages retrieved per claim")
    p.add_argument("--calibration", help="Path to saved calibrator JSON")
    p.add_argument("--no-fact-checks", action="store_true", help="Disable lexical conflict hardening")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hallucination-verifier", description="Claim-level hallucination detection."
    )
    parser.add_argument("--version", action="version", version=f"hallucination-verifier {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Check a single response")
    p_check.add_argument("text", help="Response text, @file, or - for stdin")
    p_check.add_argument("-c", "--context", action="append", help="Reference context (text or @file; repeatable)")
    p_check.add_argument("--source", action="append", help="Numbered source for citation checking (repeatable)")
    p_check.add_argument("--sample", action="append", help="Alternative LLM sample for SelfCheck (repeatable)")
    p_check.add_argument("--evidence", action="append", help="Expected facts for coverage scoring (repeatable)")
    p_check.add_argument("--coverage", action="store_true", help="Compute coverage against context/sources")
    p_check.add_argument("-f", "--format", choices=["text", "json", "markdown", "html"], default="text")
    p_check.add_argument("-o", "--output", help="Write report to file instead of stdout")
    p_check.add_argument("--no-color", action="store_true", help="Disable ANSI colors in text output")
    p_check.add_argument("--fail-on-hallucination", action="store_true", help="Exit 1 if any claim is flagged")
    _add_common_flags(p_check)
    p_check.set_defaults(func=_cmd_check)

    p_batch = sub.add_parser("batch", help="Check a JSONL file of responses")
    p_batch.add_argument("input", help="Input JSONL file")
    p_batch.add_argument("-o", "--output", help="Output JSONL file (default stdout)")
    p_batch.add_argument("--fail-on-hallucination", action="store_true")
    _add_common_flags(p_batch)
    p_batch.set_defaults(func=_cmd_batch)

    p_eval = sub.add_parser("eval", help="Evaluate detector on a labelled JSON/JSONL benchmark")
    p_eval.add_argument("dataset", help="Labelled JSON or JSONL dataset")
    p_eval.add_argument("-f", "--format", choices=["text", "json"], default="text")
    _add_common_flags(p_eval)
    p_eval.set_defaults(func=_cmd_eval)

    p_cal = sub.add_parser("calibrate", help="Fit a score calibrator on a labelled dataset")
    p_cal.add_argument("dataset", help="Labelled JSON or JSONL dataset")
    p_cal.add_argument("-o", "--output", required=True, help="Output calibrator JSON path")
    p_cal.add_argument("-m", "--method", choices=["platt", "isotonic"], default="platt")
    _add_common_flags(p_cal)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_serve = sub.add_parser("serve", help="Start the REST API and web playground")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--backend", default="lexical")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
