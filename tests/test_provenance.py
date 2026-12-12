import json

from contagio.scanner import ScanOptions, scan


def test_scan_report_contains_source_and_row_provenance(tmp_path) -> None:
    data = tmp_path / "data.json"
    data.write_text(
        json.dumps(
            [
                {"id": "train-1", "text": "shared record", "split": "train"},
                {"id": "test-1", "text": "shared record", "split": "test"},
            ]
        ),
        encoding="utf-8",
    )
    report = scan(
        [str(data)],
        options=ScanOptions(
            text_fields=["text"],
            split_field="split",
            row_id_field="id",
        ),
    )
    payload = report.to_dict()
    assert payload["inputs"][0]["source_digest"]
    assert payload["inputs"][0]["size_bytes"] == data.stat().st_size
    finding = next(
        item for item in payload["findings"] if item["category"] == "train_test_overlap"
    )
    assert finding["provenance"]["left"]["row_key"] == "test-1"
    assert finding["provenance"]["right"]["row_key"] == "train-1"
    assert payload["metrics"]["matching"]["exact_candidates"] == 1


def test_scan_report_matches_text_when_row_id_differs_and_text_fields_omitted(
    tmp_path,
) -> None:
    data = tmp_path / "data.json"
    data.write_text(
        json.dumps(
            [
                {"id": "train-1", "text": "shared record", "split": "train"},
                {"id": "test-1", "text": "shared record", "split": "test"},
            ]
        ),
        encoding="utf-8",
    )
    report = scan(
        [str(data)],
        options=ScanOptions(split_field="split", row_id_field="id"),
    )
    assert report.metrics["finding_counts"]["train_test_overlap"] == 1
    assert "synthetic_duplication" not in report.metrics["finding_counts"]
