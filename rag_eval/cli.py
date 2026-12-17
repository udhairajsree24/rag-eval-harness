"""Command line interface.

  python -m rag_eval evaluate sample_data/eval_set.jsonl --out report.md
  python -m rag_eval evaluate data.jsonl --baseline baseline.json --format html --out report.html
  python -m rag_eval compare baseline.json current.json   # exit 1 on regression
"""
from __future__ import annotations

import argparse
import json
import sys

from .dataset import load_dataset
from .report import render_html, render_markdown
from .runner import compare_runs, evaluate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag_eval")
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("evaluate", help="evaluate a JSONL dataset")
    ev.add_argument("dataset")
    ev.add_argument("--name", default="run")
    ev.add_argument("--baseline", help="previous run JSON for regression check")
    ev.add_argument("--tolerance", type=float, default=0.02)
    ev.add_argument("--format", choices=["md", "html", "json"], default="md")
    ev.add_argument("--out", help="write report here instead of stdout")
    ev.add_argument("--save-run", help="also save the run JSON here")

    cmp_parser = sub.add_parser("compare", help="compare two saved runs")
    cmp_parser.add_argument("baseline")
    cmp_parser.add_argument("current")
    cmp_parser.add_argument("--tolerance", type=float, default=0.02)

    args = parser.parse_args(argv)

    if args.command == "compare":
        with open(args.baseline) as f:
            baseline = json.load(f)
        with open(args.current) as f:
            current = json.load(f)
        result = compare_runs(baseline, current, args.tolerance)
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1

    run = evaluate(load_dataset(args.dataset), run_name=args.name)
    comparison = None
    if args.baseline:
        with open(args.baseline) as f:
            comparison = compare_runs(json.load(f), run, args.tolerance)
    if args.save_run:
        with open(args.save_run, "w") as f:
            json.dump(run, f, indent=2)
    if args.format == "json":
        output = json.dumps({"run": run, "comparison": comparison}, indent=2)
    elif args.format == "html":
        output = render_html(run, comparison)
    else:
        output = render_markdown(run, comparison)
    if args.out:
        with open(args.out, "w") as f:
            f.write(output)
        print(f"wrote {args.out}")
    else:
        print(output)
    if comparison and not comparison["passed"]:
        print("REGRESSION:", ", ".join(comparison["regressed"]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
