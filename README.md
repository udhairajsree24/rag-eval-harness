# rag-eval-harness

An offline RAG evaluation harness with regression gating — built by
**Sree Udhai Raj**, AI/ML Engineer.

Most RAG demos never measure anything. This harness scores every answer on
five metrics, renders a report, and **fails the run when a prompt or
retrieval change makes quality drop** — the check you want in CI before a
change ships.

It runs fully offline with zero API keys. The default metrics are
transparent lexical proxies (every score traces back to token overlap, so
regressions are debuggable); an optional LLM judge can complement them when
`OPENAI_API_KEY` is set.

## Metrics

| Metric | What it catches |
|---|---|
| `faithfulness` | Answer claims not supported by the retrieved contexts (hallucination) |
| `answer_relevance` | Answers that drift off the question |
| `context_precision` | Retrieved contexts that are irrelevant noise |
| `context_recall` | Reference facts the retriever failed to surface |
| `citation_accuracy` | Fabricated citation ids, and real ids attached to claims they don't support |

## Architecture

```mermaid
flowchart LR
    A[Eval dataset JSONL<br/>question · answer · contexts · reference] --> B[Metrics<br/>lexical proxies, offline]
    B --> C[Runner<br/>per-example + aggregate]
    C --> D[Report<br/>Markdown / HTML / JSON]
    C --> E{Regression gate<br/>vs baseline run}
    E -->|drop > tolerance| F[Exit 1 — block the change]
    E -->|stable / improved| G[Exit 0 — ship it]
    B -.optional.-> H[LLM judge<br/>OPENAI_API_KEY]
```

## Quickstart

```bash
git clone https://github.com/udhairajsree24/rag-eval-harness
cd rag-eval-harness

# Demo: evaluate the sample set, then watch the gate catch a bad change
python3 demo.py

# Evaluate your own dataset and save a baseline
python3 -m rag_eval evaluate sample_data/eval_set.jsonl \
    --name baseline --save-run baseline.json --out report.md

# Later: evaluate again and regression-check against the baseline
python3 -m rag_eval evaluate sample_data/eval_set.jsonl \
    --baseline baseline.json --format html --out report.html
# exit code 1 if any metric regresses beyond --tolerance (default 0.02)

# Compare two saved runs directly
python3 -m rag_eval compare baseline.json current.json

# Tests
pip install pytest && python3 -m pytest tests/ -q
```

## Dataset format

One JSON object per line:

```json
{"id": "q1", "question": "What was revenue growth?",
 "answer": "Revenue grew 18 percent [ctx-1].",
 "contexts": [{"id": "ctx-1", "text": "Revenue grew 18 percent in 2025."}],
 "reference": "Revenue grew 18 percent."}
```

Citations in the answer use `[context-id]` markers so citation accuracy can
verify both that the id exists and that the cited context supports the claim.

## Example output

From `python3 demo.py` on the bundled sample set (5 examples, including a
hallucinated dividend and an off-topic answer the harness is meant to catch):

```
| Metric | Score |
|---|---:|
| faithfulness | 0.600 |
| answer_relevance | 0.395 |
| context_precision | 0.900 |
| context_recall | 0.767 |
| citation_accuracy | 0.800 |
| overall | 0.692 |
```

The demo then simulates a prompt change that adds unsupported claims with a
fabricated citation, and the regression gate catches it:

```
REGRESSION caught in: faithfulness, answer_relevance, citation_accuracy, overall
```

A full sample report lives in [`examples/sample_report.md`](examples/sample_report.md),
with its saved run in [`examples/baseline_run.json`](examples/baseline_run.json).

## Design notes

- **Lexical proxies, honestly labeled.** These metrics approximate
  RAGAS-style faithfulness / relevance / context precision-recall without an
  LLM in the loop. They won't catch subtle semantic errors — that's what the
  optional judge is for — but they are deterministic, free, and fast enough
  to gate every commit.
- **Citation accuracy is a first-class metric.** In document QA, a
  fabricated or misattached citation is worse than no citation: it looks
  verified. The harness checks existence *and* support.
- **Regression over absolutes.** A single score means little; the gate
  compares against your last good run and blocks drops beyond a tolerance.

## Optional LLM judge

Set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL` for Azure OpenAI /
compatible endpoints, `OPENAI_MODEL` for the judge model) to enable
`rag_eval.judge.judge_record` for LLM-graded faithfulness and relevance.
Nothing in the default path requires it.

## Project layout

```
rag_eval/
  metrics.py   # faithfulness, relevance, context P/R, citation accuracy
  dataset.py   # JSONL loading + validation
  runner.py    # evaluate() + compare_runs() regression gate
  report.py    # Markdown / HTML rendering
  judge.py     # optional LLM-as-judge (opt-in via env)
  cli.py       # python -m rag_eval evaluate | compare
sample_data/   # 5-example fictional eval set
examples/      # sample report + saved baseline run
tests/         # 11 pytest tests
demo.py        # end-to-end demo incl. regression catch
```
