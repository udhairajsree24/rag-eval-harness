"""Run evaluation over a dataset and compare runs for regressions."""
from __future__ import annotations

from datetime import datetime, timezone

from . import metrics
from .dataset import EvalRecord

METRIC_NAMES = [
    "faithfulness",
    "answer_relevance",
    "context_precision",
    "context_recall",
    "citation_accuracy",
]


def evaluate_record(record: EvalRecord) -> dict:
    return {
        "id": record.id,
        "faithfulness": metrics.faithfulness(record.answer, record.context_texts),
        "answer_relevance": metrics.answer_relevance(record.question, record.answer),
        "context_precision": metrics.context_precision(
            record.context_texts, record.reference),
        "context_recall": metrics.context_recall(
            record.context_texts, record.reference),
        "citation_accuracy": metrics.citation_accuracy(
            record.answer, record.contexts_by_id),
    }


def evaluate(records: list[EvalRecord], run_name: str = "run") -> dict:
    per_example = [evaluate_record(r) for r in records]
    aggregate = {
        name: sum(e[name] for e in per_example) / len(per_example)
        for name in METRIC_NAMES
    }
    aggregate["overall"] = sum(aggregate.values()) / len(METRIC_NAMES)
    return {
        "run_name": run_name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_examples": len(records),
        "aggregate": aggregate,
        "per_example": per_example,
    }


def compare_runs(baseline: dict, current: dict, tolerance: float = 0.02) -> dict:
    """Regression comparison: a metric regresses if it drops > tolerance."""
    rows = {}
    regressed = []
    for name in METRIC_NAMES + ["overall"]:
        base = baseline["aggregate"][name]
        cur = current["aggregate"][name]
        delta = cur - base
        status = "regression" if delta < -tolerance else (
            "improved" if delta > tolerance else "stable")
        if status == "regression":
            regressed.append(name)
        rows[name] = {"baseline": base, "current": cur,
                      "delta": delta, "status": status}
    return {
        "baseline_run": baseline.get("run_name"),
        "current_run": current.get("run_name"),
        "tolerance": tolerance,
        "metrics": rows,
        "regressed": regressed,
        "passed": not regressed,
    }
