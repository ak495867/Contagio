from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from . import __version__
from .config import load_config
from .reporting import (
    SUPPORTED_REPORT_FORMATS,
    render_html,
    render_markdown,
    render_report,
    render_sarif,
)
from .scanner import ScanOptions, scan
from .similarity import SIMILARITY_MODES

__all__ = [
    "app",
    "render_html",
    "render_markdown",
    "render_report",
    "render_sarif",
]

app = typer.Typer(
    name="contagio",
    help="Detect dataset contamination across JSON, JSONL, CSV, Parquet, and Arrow files.",
    no_args_is_help=True,
    add_completion=False,
)


def _resolve_option(
    ctx: typer.Context,
    param_name: str,
    cli_value: Any,
    config: dict[str, Any],
    aliases: tuple[str, ...] = (),
) -> Any:
    source = ctx.get_parameter_source(param_name)
    if getattr(source, "name", None) == "COMMANDLINE":
        return cli_value
    for key in (param_name, *aliases):
        if key in config:
            return config[key]
    return cli_value


def _as_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, (str, Path)):
        return [str(value)]
    return [str(item) for item in value]


@app.command()
def run(
    ctx: typer.Context,
    input_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--input",
            "-i",
            help="Dataset file, directory, or glob pattern to scan. Repeat for multiple inputs.",
        ),
    ] = None,
    reference_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--reference",
            "-r",
            help="Benchmark reference file, directory, or glob. Repeat for multiple files.",
        ),
    ] = None,
    config_path: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help=(
                "TOML config file (defaults to .contagio.toml, "
                "contagio.toml, or pyproject.toml)."
            ),
        ),
    ] = None,
    text_fields: Annotated[
        list[str] | None,
        typer.Option(
            "--text-field",
            help="Field to include in normalized text. Repeat to select multiple fields.",
        ),
    ] = None,
    key_fields: Annotated[
        list[str] | None,
        typer.Option(
            "--key-field",
            help="Field matched independently (e.g. prompt or question). Repeat as needed.",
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
    group_field: Annotated[
        str | None,
        typer.Option(
            "--group-field",
            help="Entity/group field for per-group temporal leakage detection.",
        ),
    ] = None,
    row_id_field: Annotated[
        str | None,
        typer.Option("--row-id-field", help="Field used as a stable row identifier."),
    ] = None,
    train_labels: Annotated[
        list[str] | None,
        typer.Option(
            "--train-label",
            help="Additional split label treated as training data. Repeat as needed.",
        ),
    ] = None,
    test_labels: Annotated[
        list[str] | None,
        typer.Option(
            "--test-label",
            help="Additional split label treated as evaluation data. Repeat as needed.",
        ),
    ] = None,
    min_tokens: Annotated[
        int,
        typer.Option(
            "--min-tokens",
            min=0,
            help="Ignore normalized texts with fewer than this many tokens.",
        ),
    ] = 0,
    min_chars: Annotated[
        int,
        typer.Option(
            "--min-chars",
            min=0,
            help="Ignore normalized texts shorter than this many characters.",
        ),
    ] = 0,
    ignore_fingerprints: Annotated[
        list[str] | None,
        typer.Option(
            "--ignore-fingerprint",
            help="SHA-256 normalized text fingerprint to exclude from matching. Repeat as needed.",
        ),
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
    similarity_mode: Annotated[
        str,
        typer.Option(
            "--similarity-mode",
            help="Fuzzy similarity mode: ratio, partial, token_set, or max.",
        ),
    ] = "ratio",
    char_shingle_size: Annotated[
        int,
        typer.Option(
            "--char-shingle-size",
            min=0,
            max=12,
            help="Optional character n-gram shingle size for short-text candidates (0 disables).",
        ),
    ] = 0,
    ngram_size: Annotated[
        int | None,
        typer.Option(
            "--ngram-size",
            min=1,
            max=50,
            help="Optional contiguous token n-gram size for containment detection.",
        ),
    ] = None,
    containment_threshold: Annotated[
        float,
        typer.Option(
            "--containment-threshold",
            min=0.0,
            max=1.0,
            help="Minimum n-gram containment ratio when --ngram-size is enabled.",
        ),
    ] = 0.5,
    benchmark_splits: Annotated[
        list[str] | None,
        typer.Option(
            "--benchmark-split",
            help="Restrict benchmark checks to records with this split label. Repeat as needed.",
        ),
    ] = None,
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
    semantic_cache_dir: Annotated[
        Path | None,
        typer.Option(
            "--semantic-cache-dir",
            help="Directory to cache computed semantic embeddings.",
        ),
    ] = None,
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
    include_snippets: Annotated[
        bool,
        typer.Option(
            "--include-snippets",
            help="Include truncated text previews inside finding evidence.",
        ),
    ] = False,
    max_snippet_chars: Annotated[
        int,
        typer.Option(
            "--max-snippet-chars",
            min=10,
            max=2000,
            help="Maximum snippet length when --include-snippets is enabled.",
        ),
    ] = 160,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Write the report to this path instead of stdout."
        ),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option(
            "--format", help="Output format: json, jsonl, markdown, sarif, or html."
        ),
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
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Print scan stage progress to stderr."),
    ] = False,
    version: Annotated[
        bool, typer.Option("--version", help="Show the Contagio version.")
    ] = False,
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()
    try:
        config = load_config(config_path)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    resolved_inputs = _as_list(
        _resolve_option(
            ctx, "input_paths", input_paths, config, aliases=("inputs", "input")
        )
    )
    resolved_refs = _as_list(
        _resolve_option(
            ctx,
            "reference_paths",
            reference_paths,
            config,
            aliases=("references", "reference"),
        )
    )
    resolved_format = (
        _resolve_option(
            ctx, "output_format", output_format, config, aliases=("format",)
        )
        or "json"
    )
    resolved_fail_on = _resolve_option(ctx, "fail_on", fail_on, config)
    resolved_similarity_mode = _resolve_option(
        ctx, "similarity_mode", similarity_mode, config
    )
    resolved_output = _resolve_option(ctx, "output", output, config)
    if not resolved_inputs:
        raise typer.BadParameter("At least one --input path is required")
    if resolved_format not in SUPPORTED_REPORT_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_REPORT_FORMATS))
        raise typer.BadParameter(f"--format must be one of: {supported}")
    if resolved_fail_on not in {None, "low", "medium", "high"}:
        raise typer.BadParameter("--fail-on must be low, medium, or high")
    if resolved_similarity_mode not in SIMILARITY_MODES:
        supported_modes = ", ".join(sorted(SIMILARITY_MODES))
        raise typer.BadParameter(f"--similarity-mode must be one of: {supported_modes}")
    resolved_cache_dir = _resolve_option(
        ctx, "semantic_cache_dir", semantic_cache_dir, config
    )
    options = ScanOptions(
        text_fields=_as_list(
            _resolve_option(
                ctx, "text_fields", text_fields, config, aliases=("text_field",)
            )
        )
        or None,
        key_fields=_as_list(
            _resolve_option(
                ctx, "key_fields", key_fields, config, aliases=("key_field",)
            )
        )
        or None,
        split_field=_resolve_option(ctx, "split_field", split_field, config),
        timestamp_field=_resolve_option(ctx, "timestamp_field", timestamp_field, config),
        group_field=_resolve_option(ctx, "group_field", group_field, config),
        row_id_field=_resolve_option(ctx, "row_id_field", row_id_field, config),
        train_labels=_as_list(
            _resolve_option(
                ctx, "train_labels", train_labels, config, aliases=("train_label",)
            )
        )
        or None,
        test_labels=_as_list(
            _resolve_option(
                ctx, "test_labels", test_labels, config, aliases=("test_label",)
            )
        )
        or None,
        min_tokens=_resolve_option(ctx, "min_tokens", min_tokens, config),
        min_chars=_resolve_option(ctx, "min_chars", min_chars, config),
        ignore_fingerprints=_as_list(
            _resolve_option(
                ctx,
                "ignore_fingerprints",
                ignore_fingerprints,
                config,
                aliases=("ignore_fingerprint",),
            )
        )
        or None,
        paraphrase_threshold=_resolve_option(
            ctx, "paraphrase_threshold", paraphrase_threshold, config
        ),
        duplicate_threshold=_resolve_option(
            ctx, "duplicate_threshold", duplicate_threshold, config
        ),
        benchmark_threshold=_resolve_option(
            ctx, "benchmark_threshold", benchmark_threshold, config
        ),
        similarity_mode=resolved_similarity_mode,
        max_findings=_resolve_option(ctx, "max_findings", max_findings, config),
        shingle_size=_resolve_option(ctx, "shingle_size", shingle_size, config),
        char_shingle_size=_resolve_option(
            ctx, "char_shingle_size", char_shingle_size, config
        ),
        max_bucket_size=_resolve_option(ctx, "max_bucket_size", max_bucket_size, config),
        ngram_size=_resolve_option(ctx, "ngram_size", ngram_size, config),
        containment_threshold=_resolve_option(
            ctx, "containment_threshold", containment_threshold, config
        ),
        benchmark_splits=_as_list(
            _resolve_option(
                ctx,
                "benchmark_splits",
                benchmark_splits,
                config,
                aliases=("benchmark_split",),
            )
        )
        or None,
        semantic_model=_resolve_option(ctx, "semantic_model", semantic_model, config),
        semantic_threshold=_resolve_option(
            ctx, "semantic_threshold", semantic_threshold, config
        ),
        semantic_top_k=_resolve_option(ctx, "semantic_top_k", semantic_top_k, config),
        semantic_batch_size=_resolve_option(
            ctx, "semantic_batch_size", semantic_batch_size, config
        ),
        semantic_cache_dir=str(resolved_cache_dir) if resolved_cache_dir else None,
        include_snippets=_resolve_option(
            ctx, "include_snippets", include_snippets, config
        ),
        max_snippet_chars=_resolve_option(
            ctx, "max_snippet_chars", max_snippet_chars, config
        ),
    )
    progress = (lambda msg: typer.echo(msg, err=True)) if verbose else None
    try:
        report = scan(
            [str(path) for path in resolved_inputs],
            [str(path) for path in resolved_refs],
            options,
            progress=progress,
        )
    except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    report_payload = report.to_dict()
    rendered = render_report(report_payload, resolved_format)
    if resolved_output:
        out_path = Path(resolved_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        typer.echo(rendered, nl=not rendered.endswith("\n"))
    if resolved_fail_on and _has_threshold_finding(
        report_payload["findings"], resolved_fail_on
    ):
        raise typer.Exit(code=2)


def _has_threshold_finding(findings: list[dict], threshold: str) -> bool:
    rank = {"low": 1, "medium": 2, "high": 3}
    return any(rank[finding["severity"]] >= rank[threshold] for finding in findings)


if __name__ == "__main__":
    app()
