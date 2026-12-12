import json

import pytest

from contagio.loaders import load_records


def test_json_loader_supports_arrays(tmp_path) -> None:
    path = tmp_path / "train.json"
    path.write_text(json.dumps([{"text": "alpha", "split": "train"}]), encoding="utf-8")
    records, summary = load_records(path, split_field="split")
    assert len(records) == 1
    assert records[0].split == "train"
    assert summary.format == "json"


def test_jsonl_loader_supports_one_object_per_line(tmp_path) -> None:
    path = tmp_path / "test.jsonl"
    path.write_text('{"text": "alpha"}\n{"text": "beta"}\n', encoding="utf-8")
    records, summary = load_records(path)
    assert [record.text for record in records] == ["alpha", "beta"]
    assert summary.records == 2


def test_csv_loader_supports_headers(tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("text,split\nalpha,train\nbeta,test\n", encoding="utf-8")
    records, summary = load_records(path, split_field="split")
    assert records[1].split == "test"
    assert summary.splits == {"train": 1, "test": 1}


def test_parquet_loader_supports_tabular_data(tmp_path) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    path = tmp_path / "data.parquet"
    pd.DataFrame([{"text": "alpha", "split": "train"}]).to_parquet(path)
    records, summary = load_records(path, split_field="split")
    assert records[0].text == "alpha"
    assert summary.format == "parquet"


def test_loader_excludes_row_id_field_from_default_text(tmp_path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text(
        '{"id": "row-1", "text": "same text"}\n{"id": "row-2", "text": "same text"}\n',
        encoding="utf-8",
    )
    records, _ = load_records(path, row_id_field="id")
    assert records[0].text == "same text"
    assert records[1].text == "same text"
    assert records[0].fingerprint == records[1].fingerprint
    assert [record.row_key for record in records] == ["row-1", "row-2"]


def test_parquet_loader_handles_nat_timestamps(tmp_path) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    path = tmp_path / "timed.parquet"
    frame = pd.DataFrame(
        [
            {"text": "alpha", "created_at": pd.Timestamp("2025-01-01")},
            {"text": "beta", "created_at": pd.NaT},
        ]
    )
    frame.to_parquet(path)
    records, _ = load_records(path, timestamp_field="created_at")
    assert records[0].timestamp is not None
    assert records[0].timestamp.tzinfo is not None
    assert records[1].timestamp is None
