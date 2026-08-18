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
