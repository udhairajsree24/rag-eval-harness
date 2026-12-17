import json

import pytest

from rag_eval import compare_runs, evaluate, load_dataset
from rag_eval.report import render_html, render_markdown


@pytest.fixture(scope="module")
def run():
    return evaluate(load_dataset("sample_data/eval_set.jsonl"), run_name="test")


def test_evaluate_shape(run):
    assert run["n_examples"] == 5
    for name in ("faithfulness", "answer_relevance", "context_precision",
                 "context_recall", "citation_accuracy", "overall"):
        assert 0.0 <= run["aggregate"][name] <= 1.0
    assert len(run["per_example"]) == 5


def test_hallucination_example_scores_low(run):
    by_id = {e["id"]: e for e in run["per_example"]}
    assert by_id["q3-hallucination"]["citation_accuracy"] < 1.0
    assert by_id["q1-revenue"]["faithfulness"] == 1.0


def test_regression_detection(run):
    worse = json.loads(json.dumps(run))
    worse["run_name"] = "worse"
    worse["aggregate"]["faithfulness"] -= 0.2
    worse["aggregate"]["overall"] -= 0.04
    result = compare_runs(run, worse, tolerance=0.02)
    assert not result["passed"]
    assert "faithfulness" in result["regressed"]
    assert compare_runs(run, run)["passed"]


def test_reports_render(run):
    comparison = compare_runs(run, run)
    md = render_markdown(run, comparison)
    assert "# RAG evaluation" in md and "faithfulness" in md
    html = render_html(run, comparison)
    assert html.startswith("<!DOCTYPE html>") and "PASSED" in html


def test_dataset_validation(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x"}\n')
    with pytest.raises(ValueError):
        load_dataset(str(bad))
