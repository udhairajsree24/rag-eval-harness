#!/usr/bin/env python3
"""Demo: evaluate the sample set, then regression-check a degraded run."""
import copy
import json

from rag_eval import compare_runs, evaluate, load_dataset
from rag_eval.report import render_markdown


def main() -> None:
    records = load_dataset("sample_data/eval_set.jsonl")
    run = evaluate(records, run_name="sample-baseline")
    print(render_markdown(run))

    # Simulate a prompt change that made answers worse: the model starts
    # adding unsupported claims with fabricated citations. The regression
    # gate should catch the faithfulness / citation-accuracy drop.
    degraded = copy.deepcopy(records)
    for record in degraded:
        record.answer += (
            " Analysts also expect a major acquisition next quarter "
            "and a special dividend for shareholders [analyst-note].")
    current = evaluate(degraded, run_name="after-prompt-change")
    comparison = compare_runs(run, current, tolerance=0.02)
    print("Regression check vs baseline:")
    print(json.dumps(comparison, indent=2))
    print("PASSED" if comparison["passed"] else
          f"REGRESSION caught in: {', '.join(comparison['regressed'])}")


if __name__ == "__main__":
    main()
