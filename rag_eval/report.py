"""Render evaluation runs (and optional regression comparisons)."""
from __future__ import annotations

import html

from .runner import METRIC_NAMES


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def render_markdown(run: dict, comparison: dict | None = None) -> str:
    lines = [
        f"# RAG evaluation — {run['run_name']}",
        "",
        f"- Examples: {run['n_examples']}",
        f"- Created: {run['created_at']}",
        "",
        "## Aggregate",
        "",
        "| Metric | Score |",
        "|---|---:|",
    ]
    for name in METRIC_NAMES + ["overall"]:
        lines.append(f"| {name} | {_fmt(run['aggregate'][name])} |")
    if comparison:
        verdict = "PASSED" if comparison["passed"] else (
            "REGRESSION in " + ", ".join(comparison["regressed"]))
        lines += ["", f"## Regression vs {comparison['baseline_run']}: {verdict}",
                  "", "| Metric | Baseline | Current | Delta | Status |",
                  "|---|---:|---:|---:|---|"]
        for name, row in comparison["metrics"].items():
            lines.append(
                f"| {name} | {_fmt(row['baseline'])} | {_fmt(row['current'])} "
                f"| {row['delta']:+.3f} | {row['status']} |")
    lines += ["", "## Per example", "",
              "| ID | " + " | ".join(METRIC_NAMES) + " |",
              "|---|" + "---:|" * len(METRIC_NAMES)]
    for e in run["per_example"]:
        lines.append("| " + e["id"] + " | " +
                     " | ".join(_fmt(e[n]) for n in METRIC_NAMES) + " |")
    lines.append("")
    return "\n".join(lines)


def render_html(run: dict, comparison: dict | None = None) -> str:
    def table(headers, rows):
        head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        body = "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
            for row in rows)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    agg_rows = [(n, _fmt(run["aggregate"][n])) for n in METRIC_NAMES + ["overall"]]
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>RAG evaluation — {html.escape(run['run_name'])}</title>",
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;color:#111}"
        "table{border-collapse:collapse;margin:1rem 0}"
        "th,td{border:1px solid #ccc;padding:.4rem .8rem;text-align:left}"
        "th{background:#f3f4f6}</style></head><body>",
        f"<h1>RAG evaluation — {html.escape(run['run_name'])}</h1>",
        f"<p>Examples: {run['n_examples']} · Created: {html.escape(run['created_at'])}</p>",
        "<h2>Aggregate</h2>", table(["Metric", "Score"], agg_rows),
    ]
    if comparison:
        verdict = "PASSED" if comparison["passed"] else (
            "REGRESSION in " + ", ".join(comparison["regressed"]))
        rows = [(n, _fmt(r["baseline"]), _fmt(r["current"]),
                 f"{r['delta']:+.3f}", r["status"])
                for n, r in comparison["metrics"].items()]
        parts += [f"<h2>Regression vs {html.escape(str(comparison['baseline_run']))}: "
                  f"{html.escape(verdict)}</h2>",
                  table(["Metric", "Baseline", "Current", "Delta", "Status"], rows)]
    rows = [(e["id"], *(_fmt(e[n]) for n in METRIC_NAMES))
            for e in run["per_example"]]
    parts += ["<h2>Per example</h2>",
              table(["ID"] + METRIC_NAMES, rows), "</body></html>"]
    return "\n".join(parts)
