import json

from typer.testing import CliRunner

from contagio.cli import app, render_report
from contagio.config import load_config


def test_config_auto_discovers_pyproject_tool_contagio(tmp_path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "demo"\n\n[tool.contagio]\nsplit_field = "split"\nmin_tokens = 3\n',
        encoding="utf-8",
    )
    loaded = load_config(cwd=tmp_path)
    assert loaded == {"split_field": "split", "min_tokens": 3}


def test_cli_ngram_and_verbose_progress(tmp_path) -> None:
    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    train.write_text(
        '{"text": "system prefix calculate the exact area of this triangle carefully"}\n',
        encoding="utf-8",
    )
    test.write_text(
        '{"text": "calculate the exact area of this triangle"}\n',
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--input",
            str(train),
            "--input",
            str(test),
            "--ngram-size",
            "5",
            "--containment-threshold",
            "0.8",
            "--verbose",
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["metrics"]["finding_counts"]["ngram_contamination"] == 1
    assert "Loading input and reference datasets..." in result.stderr


def test_config_file_merges_with_cli_overrides(tmp_path) -> None:
    data = tmp_path / "data.json"
    data.write_text(
        json.dumps(
            [
                {"question": "what is gravity", "answer": "a", "split": "train"},
                {"question": "what is gravity", "answer": "b", "split": "test"},
            ]
        ),
        encoding="utf-8",
    )
    config = tmp_path / "contagio.toml"
    config.write_text(
        f'input = ["{data.as_posix()}"]\n'
        'split_field = "split"\n'
        'key_field = ["question"]\n'
        'format = "markdown"\n'
        "include_snippets = true\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    md_result = runner.invoke(app, ["--config", str(config)])
    assert md_result.exit_code == 0
    assert "# Contagio Report" in md_result.stdout
    assert "train_test_overlap" in md_result.stdout

    json_result = runner.invoke(app, ["--config", str(config), "--format", "json"])
    assert json_result.exit_code == 0
    payload = json.loads(json_result.stdout)
    assert payload["findings"][0]["evidence"]["match_scope"] == "key_fields"
    assert "left_snippet" in payload["findings"][0]["evidence"]


def test_render_jsonl_sarif_and_html_formats(tmp_path) -> None:
    sample = tmp_path / "train.jsonl"
    sample.write_text('{"text": "shared <script>alert(1)</script>"}\n', encoding="utf-8")
    test_file = tmp_path / "test.jsonl"
    test_file.write_text('{"text": "shared <script>alert(1)</script>"}\n', encoding="utf-8")
    runner = CliRunner()

    sarif_res = runner.invoke(
        app,
        ["--input", str(sample), "--input", str(test_file), "--format", "sarif"],
    )
    assert sarif_res.exit_code == 0
    sarif = json.loads(sarif_res.stdout)
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["results"][0]["ruleId"] == "train_test_overlap"
    assert sarif["runs"][0]["results"][0]["level"] == "error"

    html_res = runner.invoke(
        app,
        [
            "--input",
            str(sample),
            "--input",
            str(test_file),
            "--format",
            "html",
            "--include-snippets",
        ],
    )
    assert html_res.exit_code == 0
    assert "<!DOCTYPE html>" in html_res.stdout
    assert "<script>alert(1)</script>" not in html_res.stdout
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_res.stdout

    jsonl = render_report(
        {
            "generated_at": "now",
            "inputs": [],
            "findings": [
                {
                    "category": "train_test_overlap",
                    "severity": "high",
                    "source": "a.jsonl",
                    "record_indices": [0],
                    "similarity": 1.0,
                    "message": "overlap",
                }
            ],
            "metrics": {"input_records": 2, "reference_records": 0, "finding_count": 1},
        },
        "jsonl",
    )
    lines = [json.loads(line) for line in jsonl.splitlines()]
    assert [line["type"] for line in lines] == ["finding", "summary"]
