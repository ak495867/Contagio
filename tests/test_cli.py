import json

from typer.testing import CliRunner

from contagio.cli import app, render_report
from contagio.scanner import ScanOptions, scan


def test_scanner_infers_train_and_test_from_filenames(tmp_path) -> None:
    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    train.write_text('{"text": "shared record"}\n', encoding="utf-8")
    test.write_text('{"text": "shared record"}\n', encoding="utf-8")
    report = scan([str(train), str(test)], options=ScanOptions())
    assert report.metrics["finding_counts"]["train_test_overlap"] == 1


def test_render_markdown_includes_findings() -> None:
    rendered = render_report(
        {
            "generated_at": "now",
            "inputs": [],
            "findings": [],
            "metrics": {"input_records": 0, "reference_records": 0, "finding_count": 0},
        },
        "markdown",
    )
    assert "# Contagio Report" in rendered
    assert "No contamination findings" in rendered


def test_cli_writes_json_and_can_fail_on_high(tmp_path) -> None:
    data = tmp_path / "data.json"
    data.write_text(
        json.dumps(
            [
                {"text": "shared record", "split": "train"},
                {"text": "shared record", "split": "test"},
            ]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "report.json"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--input",
            str(data),
            "--split-field",
            "split",
            "--output",
            str(output),
            "--fail-on",
            "high",
        ],
    )
    assert result.exit_code == 2
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["metrics"]["finding_counts"]["train_test_overlap"] == 1
    assert "synthetic_duplication" not in payload["metrics"]["finding_counts"]


def test_scanner_infers_development_split_from_filename(tmp_path) -> None:
    train = tmp_path / "train.jsonl"
    dev = tmp_path / "development.jsonl"
    train.write_text('{"text": "shared record"}\n', encoding="utf-8")
    dev.write_text('{"text": "shared record"}\n', encoding="utf-8")
    report = scan([str(train), str(dev)], options=ScanOptions())
    assert report.metrics["finding_counts"]["train_test_overlap"] == 1


def test_cli_detects_cross_file_same_split_synthetic_duplication(tmp_path) -> None:
    part_a = tmp_path / "shard_a.jsonl"
    part_b = tmp_path / "shard_b.jsonl"
    part_a.write_text('{"text": "repeated shard item"}\n', encoding="utf-8")
    part_b.write_text('{"text": "repeated shard item"}\n', encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["--input", str(part_a), "--input", str(part_b), "--fail-on", "medium"],
    )
    assert result.exit_code == 2
    payload = json.loads(result.stdout)
    assert payload["metrics"]["finding_counts"]["synthetic_duplication"] == 1
    finding = payload["findings"][0]
    assert len(finding["evidence"]["sources"]) == 2
    assert len(finding["provenance"]["records"]) == 2


def test_max_findings_prioritizes_high_severity_and_computes_rates(tmp_path) -> None:
    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    reference = tmp_path / "benchmark.jsonl"
    train.write_text(
        '{"text": "duplicate train prompt one"}\n'
        '{"text": "duplicate train prompt one"}\n'
        '{"text": "benchmark exact leak item"}\n',
        encoding="utf-8",
    )
    test.write_text(
        '{"text": "clean eval item"}\n'
        '{"text": "benchmark exact leak item"}\n',
        encoding="utf-8",
    )
    reference.write_text('{"text": "benchmark exact leak item"}\n', encoding="utf-8")
    report = scan(
        [str(train), str(test)],
        [str(reference)],
        options=ScanOptions(max_findings=2),
    )
    assert len(report.findings) == 2
    assert all(finding.severity == "high" for finding in report.findings)
    assert report.metrics["contamination"]["test_records"] == 2
    assert report.metrics["contamination"]["test_contamination_rate"] == 0.5
    assert report.metrics["timings"]["total_seconds"] >= 0.0


def test_cli_supports_custom_labels_min_tokens_and_partial_mode(tmp_path) -> None:
    data = tmp_path / "data.jsonl"
    data.write_text(
        '{"prompt": "yes", "split": "sft"}\n'
        '{"prompt": "yes", "split": "holdout"}\n'
        '{"prompt": "System: explain quantum tunneling in simple words please", "split": "sft"}\n'
        '{"prompt": "explain quantum tunneling in simple words please", "split": "holdout"}\n',
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--input",
            str(data),
            "--split-field",
            "split",
            "--train-label",
            "sft",
            "--test-label",
            "holdout",
            "--min-tokens",
            "2",
            "--similarity-mode",
            "partial",
            "--paraphrase-threshold",
            "0.95",
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert "train_test_overlap" not in payload["metrics"]["finding_counts"]
    assert payload["metrics"]["finding_counts"]["paraphrase_leakage"] == 1
    assert payload["metrics"]["contamination"]["filtered_records"] == 2
