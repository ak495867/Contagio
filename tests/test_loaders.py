import gzip
import json

import pytest

from contagio.loaders import expand_input_paths, load_records
from contagio.normalize import fingerprint_text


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


def test_gzip_jsonl_and_csv_loaders(tmp_path) -> None:
    jsonl_gz = tmp_path / "train.jsonl.gz"
    with gzip.open(jsonl_gz, "wt", encoding="utf-8") as handle:
        handle.write('{"text": "alpha"}\n')
    records, summary = load_records(jsonl_gz)
    assert summary.format == "jsonl"
    assert records[0].text == "alpha"

    csv_gz = tmp_path / "test.csv.gz"
    with gzip.open(csv_gz, "wt", encoding="utf-8", newline="") as handle:
        handle.write("text,split\nbeta,test\n")
    csv_records, csv_summary = load_records(csv_gz, split_field="split")
    assert csv_summary.format == "csv"
    assert csv_records[0].split == "test"


def test_arrow_ipc_loader_and_path_expansion(tmp_path) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.ipc as ipc

    arrow_path = tmp_path / "shard.arrow"
    table = pa.table({"text": ["alpha", "beta"], "split": ["train", "test"]})
    with pa.OSFile(str(arrow_path), "wb") as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    expanded = expand_input_paths([str(tmp_path)])
    assert expanded == [str(arrow_path.resolve())]
    records, summary = load_records(arrow_path, split_field="split")
    assert summary.format == "arrow"
    assert [record.text for record in records] == ["alpha", "beta"]

    stream_path = tmp_path / "stream.ipc"
    with pa.OSFile(str(stream_path), "wb") as sink:
        with ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    stream_records, stream_summary = load_records(stream_path, split_field="split")
    assert stream_summary.format == "arrow"
    assert [record.text for record in stream_records] == ["alpha", "beta"]

    data_json = tmp_path / "wrapped.json"
    data_json.write_text(json.dumps({"data": [{"text": "wrapped item"}]}), encoding="utf-8")
    globbed = expand_input_paths([str(tmp_path / "*.json")])
    assert globbed == [str(data_json.resolve())]
    wrapped_records, _ = load_records(data_json)
    assert wrapped_records[0].text == "wrapped item"


def test_loader_filters_short_and_ignored_records_and_keeps_snippets(tmp_path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text(
        '{"text": "yes"}\n'
        '{"text": "Boilerplate header line"}\n'
        '{"text": "Actual training question with enough tokens"}\n',
        encoding="utf-8",
    )
    ignored = {fingerprint_text("boilerplate header line")}
    records, summary = load_records(
        path,
        min_tokens=3,
        ignore_fingerprints=ignored,
        include_snippets=True,
        max_snippet_chars=24,
    )
    assert summary.filtered_records == 2
    assert [record.text_eligible for record in records] == [False, False, True]
    assert records[2].snippet.endswith("...")
    assert len(records[2].snippet) <= 24
