from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

SUPPORTED_REPORT_FORMATS = {"json", "jsonl", "markdown", "sarif", "html"}

_SARIF_LEVEL = {
    "high": "error",
    "medium": "warning",
    "low": "note",
}

_RULE_DESCRIPTIONS = {
    "train_test_overlap": "Exact normalized text crosses train and evaluation splits.",
    "paraphrase_leakage": "High-similarity text crosses train and evaluation splits.",
    "temporal_leakage": "Training records occur at or after the earliest evaluation timestamp.",
    "synthetic_duplication": "Exact or near-duplicate record cluster within the same split.",
    "benchmark_contamination": "Input record matches a supplied benchmark reference.",
    "ngram_contamination": "Record shares contiguous token n-grams across splits or references.",
    "semantic_leakage": "Embedding-near record crosses train and evaluation splits.",
    "semantic_benchmark_contamination": "Embedding-near record matches a supplied reference.",
}


def render_report(report: dict[str, Any], output_format: str) -> str:
    if output_format == "json":
        return json.dumps(report, indent=2, ensure_ascii=False, default=str)
    if output_format == "jsonl":
        lines = [
            json.dumps({"type": "finding", **finding}, ensure_ascii=False, default=str)
            for finding in report["findings"]
        ]
        lines.append(
            json.dumps(
                {
                    "type": "summary",
                    "metrics": report["metrics"],
                    "inputs": report["inputs"],
                },
                ensure_ascii=False,
                default=str,
            )
        )
        return "\n".join(lines)
    if output_format == "sarif":
        return render_sarif(report)
    if output_format == "html":
        return render_html(report)
    return render_markdown(report)


def render_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    matching = metrics.get("matching", {})
    contamination = metrics.get("contamination", {})
    lines = [
        "# Contagio Report",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "## Summary",
        "",
        (
            f"Scanned **{metrics['input_records']}** records and emitted "
            f"**{metrics['finding_count']}** findings."
        ),
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Input records | {metrics['input_records']} |",
        f"| Reference records | {metrics['reference_records']} |",
        f"| Filtered records | {contamination.get('filtered_records', 0)} |",
        f"| Findings | {metrics['finding_count']} |",
        (
            f"| Test contamination rate | "
            f"{contamination.get('test_contamination_rate', 0.0):.2%} |"
        ),
        (
            f"| Benchmark contamination rate | "
            f"{contamination.get('benchmark_contamination_rate', 0.0):.2%} |"
        ),
        f"| Exact candidates | {matching.get('exact_candidates', 0)} |",
        f"| Approximate candidates | {matching.get('approximate_candidates', 0)} |",
        f"| Approximate comparisons | {matching.get('approximate_comparisons', 0)} |",
        f"| N-gram candidates | {matching.get('ngram_candidates', 0)} |",
        f"| Semantic candidates | {matching.get('semantic_candidates', 0)} |",
        "",
        "## Findings",
        "",
    ]
    if not report["findings"]:
        lines.append("No contamination findings were detected.")
        return "\n".join(lines)
    lines.extend(
        [
            "| Category | Severity | Source | Records | Similarity | Message |",
            "| --- | --- | --- | --- | ---: | --- |",
        ]
    )
    for finding in report["findings"]:
        similarity = (
            "" if finding["similarity"] is None else f"{finding['similarity']:.3f}"
        )
        records = ", ".join(str(index) for index in finding["record_indices"])
        message = finding["message"].replace("|", "\\|")
        lines.append(
            f"| {finding['category']} | {finding['severity']} | `{finding['source']}` | "
            f"{records} | {similarity} | {message} |"
        )
    return "\n".join(lines)


def _artifact_uri(source: str) -> str:
    try:
        return Path(source).as_uri()
    except ValueError:
        return source


def render_sarif(report: dict[str, Any]) -> str:
    findings = report.get("findings", [])
    categories = sorted(
        {finding["category"] for finding in findings} | set(_RULE_DESCRIPTIONS)
    )
    rules = [
        {
            "id": category,
            "name": category,
            "shortDescription": {
                "text": _RULE_DESCRIPTIONS.get(category, category),
            },
        }
        for category in categories
    ]
    results = []
    for finding in findings:
        indices = finding.get("record_indices") or [0]
        first_row = max(1, int(indices[0]) + 1)
        results.append(
            {
                "ruleId": finding["category"],
                "level": _SARIF_LEVEL.get(finding["severity"], "warning"),
                "message": {"text": finding["message"]},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": _artifact_uri(finding["source"])},
                            "region": {"startLine": first_row},
                        }
                    }
                ],
                "properties": {
                    "severity": finding["severity"],
                    "similarity": finding.get("similarity"),
                    "record_indices": finding.get("record_indices", []),
                    "related_source": finding.get("related_source"),
                    "related_indices": finding.get("related_indices", []),
                    "evidence": finding.get("evidence", {}),
                },
            }
        )
    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": report.get("tool", "contagio"),
                        "version": report.get("version", "0.2.0"),
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif, indent=2, ensure_ascii=False, default=str)


def render_html(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    contamination = metrics.get("contamination", {})
    timings = metrics.get("timings", {})
    findings = report.get("findings", [])
    rows_html: list[str] = []
    for finding in findings:
        sev = html.escape(str(finding["severity"]))
        cat = html.escape(str(finding["category"]))
        src = html.escape(str(finding["source"]))
        recs = html.escape(", ".join(str(idx) for idx in finding.get("record_indices", [])))
        sim = (
            "-"
            if finding.get("similarity") is None
            else f"{float(finding['similarity']):.3f}"
        )
        msg = html.escape(str(finding["message"]))
        evidence = finding.get("evidence", {})
        snippet_parts = []
        if evidence.get("left_snippet"):
            snippet_parts.append(f"L: {evidence['left_snippet']}")
        if evidence.get("right_snippet"):
            snippet_parts.append(f"R: {evidence['right_snippet']}")
        if evidence.get("snippets"):
            snippet_parts.append(" | ".join(str(s) for s in evidence["snippets"][:3]))
        snippet_html = (
            f"<div class='snippet'>{html.escape(' // '.join(snippet_parts))}</div>"
            if snippet_parts
            else ""
        )
        rows_html.append(
            f"<tr data-severity='{sev}' data-category='{cat}'>"
            f"<td><span class='badge badge-{sev}'>{sev}</span></td>"
            f"<td><code>{cat}</code></td>"
            f"<td><code>{src}</code></td>"
            f"<td>{recs}</td>"
            f"<td class='num'>{sim}</td>"
            f"<td>{msg}{snippet_html}</td>"
            "</tr>"
        )
    table_body = (
        "\n".join(rows_html)
        if rows_html
        else "<tr><td colspan='6'>No contamination findings were detected.</td></tr>"
    )
    generated = html.escape(str(report.get("generated_at", "")))
    version = html.escape(str(report.get("version", "")))
    test_rate = f"{contamination.get('test_contamination_rate', 0.0):.2%}"
    bench_rate = f"{contamination.get('benchmark_contamination_rate', 0.0):.2%}"
    total_sec = f"{timings.get('total_seconds', 0.0):.2f}s"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Contagio Report</title>
<style>
  body {{
    font-family: system-ui, -apple-system, sans-serif;
    margin: 2rem auto;
    max-width: 1120px;
    color: #111827;
    padding: 0 1rem;
  }}
  h1 {{ margin-bottom: 0.25rem; }}
  .meta {{ color: #6b7280; font-size: 0.9rem; margin-bottom: 1.5rem; }}
  .cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.5rem;
  }}
  .card {{
    border: 1px solid #e5e7eb;
    border-radius: 8px;
    padding: 0.85rem;
    background: #f9fafb;
  }}
  .card .label {{ font-size: 0.8rem; color: #6b7280; }}
  .card .value {{ font-size: 1.35rem; font-weight: 700; margin-top: 0.25rem; }}
  .controls {{ margin-bottom: 1rem; display: flex; gap: 0.75rem; align-items: center; }}
  select {{ padding: 0.35rem 0.6rem; border-radius: 6px; border: 1px solid #d1d5db; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{
    border-bottom: 1px solid #e5e7eb;
    padding: 0.6rem 0.5rem;
    text-align: left;
    vertical-align: top;
  }}
  th {{ background: #f3f4f6; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{
    padding: 0.15rem 0.45rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
  }}
  .badge-high {{ background: #fee2e2; color: #991b1b; }}
  .badge-medium {{ background: #fef3c7; color: #92400e; }}
  .badge-low {{ background: #dbeafe; color: #1e40af; }}
  .snippet {{
    margin-top: 0.3rem;
    font-size: 0.8rem;
    color: #4b5563;
    background: #f3f4f6;
    padding: 0.3rem 0.5rem;
    border-radius: 4px;
    word-break: break-word;
  }}
</style>
</head>
<body>
  <h1>Contagio Report</h1>
  <div class="meta">
    Version {version} &middot; Generated {generated} &middot; Scan time {total_sec}
  </div>
  <div class="cards">
    <div class="card">
      <div class="label">Input Records</div>
      <div class="value">{metrics['input_records']}</div>
    </div>
    <div class="card">
      <div class="label">Reference Records</div>
      <div class="value">{metrics['reference_records']}</div>
    </div>
    <div class="card">
      <div class="label">Findings</div>
      <div class="value">{metrics['finding_count']}</div>
    </div>
    <div class="card">
      <div class="label">Test Contamination</div>
      <div class="value">{test_rate}</div>
    </div>
    <div class="card">
      <div class="label">Benchmark Contamination</div>
      <div class="value">{bench_rate}</div>
    </div>
  </div>
  <div class="controls">
    <label>Severity:
      <select id="severityFilter" onchange="filterRows()">
        <option value="all">All</option>
        <option value="high">High</option>
        <option value="medium">Medium</option>
        <option value="low">Low</option>
      </select>
    </label>
  </div>
  <table>
    <thead>
      <tr><th>Severity</th><th>Category</th><th>Source</th><th>Records</th><th>Similarity</th><th>Message</th></tr>
    </thead>
    <tbody id="findingsBody">
      {table_body}
    </tbody>
  </table>
<script>
function filterRows() {{
  const sev = document.getElementById('severityFilter').value;
  document.querySelectorAll('#findingsBody tr').forEach((row) => {{
    const match = sev === 'all' || !row.dataset.severity || row.dataset.severity === sev;
    row.style.display = match ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
