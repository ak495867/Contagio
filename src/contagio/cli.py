from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from . import __version__
from .scanner import ScanOptions, scan

app = typer.Typer(
    name="contagio",
    help="Detect dataset contamination across JSON, JSONL, CSV, and Parquet files.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def run(
    input_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--input", "-i", help="Dataset file to scan. Repeat for multiple files."
        ),
    ] = None,
    reference_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--reference",
            "-r",
            help="Benchmark reference file. Repeat for multiple files.",
        ),
    ] = None,
    text_fields: Annotated[
        list[str] | None,
        typer.Option(
            "--text-field",
            help="Field to include in normalized text. Repeat to select multiple fields.",
        ),
    ] = None,
    split_field: Annotated[
        str | None,
        typer.Option("--split-field", help="Field containing train/test split labels."),
    ] = None,
    timestamp_field: Annotated[
        str | None,
        typer.Option("--timestamp-field", help="Field containing ISO-8601 timestamps."),
    ] = None,
    row_id_field: Annotated[
        str | None,
        typer.Option("--row-id-field", help="Field used as a stable row identifier."),
    ] = None,
    paraphrase_threshold: Annotated[
        float,
        typer.Option(
            "--paraphrase-threshold",
            min=0.0,
            max=1.0,
            help="Similarity threshold for train/test paraphrase leakage.",
        ),
    ] = 0.9,
    duplicate_threshold: Annotated[
        float,
        typer.Option(
            "--duplicate-threshold",
            min=0.0,
            max=1.0,
            help="Similarity threshold for repeated records within the same split.",
        ),
    ] = 0.96,
    benchmark_threshold: Annotated[
        float,
        typer.Option(
            "--benchmark-threshold",
            min=0.0,
            max=1.0,
            help="Similarity threshold against reference datasets.",
        ),
    ] = 0.9,
    semantic_model: Annotated[
        str | None,
        typer.Option(
            "--semantic-model",
            help="SentenceTransformers model name for semantic matching.",
        ),
    ] = None,
    semantic_threshold: Annotated[
        float,
        typer.Option(
            "--semantic-threshold",
            min=0.0,
            max=1.0,
            help="Cosine threshold for semantic matches.",
        ),
    ] = 0.82,
    semantic_top_k: Annotated[
        int,
        typer.Option(
            "--semantic-top-k", min=1, help="Number of semantic neighbors per record."
        ),
    ] = 5,
    semantic_batch_size: Annotated[
        int, typer.Option("--semantic-batch-size", min=1, help="Embedding batch size.")
    ] = 64,
    max_findings: Annotated[
        int,
        typer.Option(
            "--max-findings", min=1, help="Maximum findings emitted in the report."
        ),
    ] = 1000,
    shingle_size: Annotated[
        int,
        typer.Option(
            "--shingle-size",
            min=1,
            max=10,
            help="Token shingle size for candidate generation.",
        ),
    ] = 3,
    max_bucket_size: Annotated[
        int,
        typer.Option(
            "--max-bucket-size", min=1, help="Skip oversized shingle buckets."
        ),
    ] = 200,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Write the report to this path instead of stdout."
        ),
    ] = None,
    output_format: Annotated[
        str, typer.Option("--format", help="Output format: json, jsonl, or markdown.")
    ] = "json",
    fail_on: Annotated[
        str | None,
        typer.Option(
            "--fail-on",
            help=(
                "Exit with code 2 when findings at this severity or higher exist: "
                "low, medium, high."
            ),
        ),
    ] = None,
    version: Annotated[
        bool, typer.Option("--version", help="Show the Contagio version.")
    ] = False,
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()
    input_paths = input_paths or []
    reference_paths = reference_paths or []
    text_fields = text_fields or []
    if not input_paths:
        raise typer.BadParameter("At least one --input path is required")
    if output_format not in {"json", "jsonl", "markdown"}:
        raise typer.BadParameter("--format must be json, jsonl, or markdown")
    if fail_on not in {None, "low", "medium", "high"}:
        raise typer.BadParameter("--fail-on must be low, medium, or high")
    options = ScanOptions(
        text_fields=text_fields or None,
        split_field=split_field,
        timestamp_field=timestamp_field,
        row_id_field=row_id_field,
        paraphrase_threshold=paraphrase_threshold,
        duplicate_threshold=duplicate_threshold,
        benchmark_threshold=benchmark_threshold,
        max_findings=max_findings,
        shingle_size=shingle_size,
        max_bucket_size=max_bucket_size,
        semantic_model=semantic_model,
        semantic_threshold=semantic_threshold,
        semantic_top_k=semantic_top_k,
        semantic_batch_size=semantic_batch_size,
    )
    try:
        report = scan(
            [str(path) for path in input_paths],
            [str(path) for path in reference_paths],
            options,
        )
    except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    report_payload = report.to_dict()
    rendered = render_report(report_payload, output_format)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        typer.echo(rendered, nl=not rendered.endswith("\n"))
    if fail_on and _has_threshold_finding(report_payload["findings"], fail_on):
        raise typer.Exit(code=2)


def render_report(report: dict, output_format: str) -> str:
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
    return render_markdown(report)


def render_markdown(report: dict) -> str:
    metrics = report["metrics"]
    matching = metrics.get("matching", {})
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
        f"| Findings | {metrics['finding_count']} |",
        f"| Exact candidates | {matching.get('exact_candidates', 0)} |",
        f"| Approximate candidates | {matching.get('approximate_candidates', 0)} |",
        f"| Approximate comparisons | {matching.get('approximate_comparisons', 0)} |",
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


def _has_threshold_finding(findings: list[dict], threshold: str) -> bool:
    rank = {"low": 1, "medium": 2, "high": 3}
    return any(rank[finding["severity"]] >= rank[threshold] for finding in findings)


if __name__ == "__main__":
    app()
