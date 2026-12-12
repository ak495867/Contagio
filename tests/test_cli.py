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
