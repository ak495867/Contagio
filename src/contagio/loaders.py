from __future__ import annotations

import csv
import glob
import gzip
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

from .models import Record, SourceSummary
from .normalize import (
    clean_text,
    combine_text,
    fingerprint_text,
    make_snippet,
    parse_timestamp,
    split_value,
)

SUPPORTED_FORMATS = {".json", ".jsonl", ".ndjson", ".csv", ".parquet", ".arrow", ".ipc"}
COMPRESSED_FORMATS = {".json", ".jsonl", ".ndjson", ".csv"}


def _is_gzip(path: Path) -> bool:
    return path.suffix.lower() == ".gz"


def _effective_suffix(path: Path) -> str:
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if len(suffixes) >= 2 and suffixes[-1] == ".gz":
        return suffixes[-2]
    return suffixes[-1] if suffixes else ""


def is_supported_path(path: Path) -> bool:
    if _is_gzip(path):
        return _effective_suffix(path) in COMPRESSED_FORMATS
    return _effective_suffix(path) in SUPPORTED_FORMATS


def detect_format(path: Path) -> str:
    suffix = _effective_suffix(path)
    valid = COMPRESSED_FORMATS if _is_gzip(path) else SUPPORTED_FORMATS
    if suffix not in valid:
        supported = ", ".join(sorted(SUPPORTED_FORMATS))
        raise ValueError(
            f"Unsupported file format: {suffix or '<none>'}. Supported formats: {supported}"
        )
    if suffix in {".jsonl", ".ndjson"}:
        return "jsonl"
    if suffix in {".arrow", ".ipc"}:
        return "arrow"
    return suffix[1:]


def expand_input_paths(paths: list[str]) -> list[str]:
    expanded: list[str] = []
    for raw in paths:
        if any(char in raw for char in "*?["):
            pattern = str(Path(raw).expanduser())
            matches = [
                str(Path(match).resolve())
                for match in sorted(glob.glob(pattern, recursive=True))
                if Path(match).is_file() and is_supported_path(Path(match))
            ]
            if not matches:
                raise FileNotFoundError(raw)
            expanded.extend(matches)
            continue
        candidate = Path(raw).expanduser().resolve()
        if candidate.is_dir():
            files = [
                str(item)
                for item in sorted(candidate.rglob("*"))
                if item.is_file() and is_supported_path(item)
            ]
            if not files:
                raise FileNotFoundError(candidate)
            expanded.extend(files)
            continue
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        expanded.append(str(candidate))
    return list(dict.fromkeys(expanded))


def compute_file_digest(path: Path, chunk_size: int = 1048576) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _open_text(path: Path, newline: str | None = None) -> IO[str]:
    if _is_gzip(path):
        return gzip.open(path, "rt", encoding="utf-8", newline=newline)
    return path.open("r", encoding="utf-8", newline=newline)


def _iter_jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    with _open_text(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            value = line.strip()
            if not value:
                continue
            parsed = json.loads(value)
            if not isinstance(parsed, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            yield parsed


def _iter_json_rows(path: Path) -> Iterator[dict[str, Any]]:
    with _open_text(path) as handle:
        parsed = json.load(handle)
    if isinstance(parsed, dict):
        if isinstance(parsed.get("data"), list):
            parsed = parsed["data"]
        else:
            parsed = [parsed]
    if not isinstance(parsed, list) or not all(
        isinstance(item, dict) for item in parsed
    ):
        raise ValueError(
            f"{path} must contain a JSON object, an array of objects, "
            "or an object with a data array"
        )
    yield from parsed


def _iter_csv_rows(path: Path) -> Iterator[dict[str, Any]]:
    with _open_text(path, newline="") as handle:
        yield from csv.DictReader(handle)


def _iter_parquet_rows(path: Path) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Parquet support requires pyarrow") from exc
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=4096):
        yield from batch.to_pylist()


def _iter_arrow_rows(path: Path) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow as pa
        import pyarrow.ipc as ipc
    except ImportError as exc:
        raise RuntimeError("Arrow IPC support requires pyarrow") from exc
    try:
        with pa.memory_map(str(path), "r") as source:
            reader = ipc.open_file(source)
            for index in range(reader.num_record_batches):
                yield from reader.get_batch(index).to_pylist()
    except pa.ArrowInvalid:
        with pa.OSFile(str(path), "rb") as source:
            reader = ipc.open_stream(source)
            for batch in reader:
                yield from batch.to_pylist()


def iter_rows(path: Path) -> tuple[Iterator[dict[str, Any]], str]:
    file_format = detect_format(path)
    if file_format == "jsonl":
        return _iter_jsonl_rows(path), file_format
    if file_format == "json":
        return _iter_json_rows(path), file_format
    if file_format == "csv":
        return _iter_csv_rows(path), file_format
    if file_format == "parquet":
        return _iter_parquet_rows(path), file_format
    return _iter_arrow_rows(path), file_format


def read_rows(path: Path) -> tuple[list[dict[str, Any]], str]:
    rows, file_format = iter_rows(path)
    return list(rows), file_format


def load_records(
    path: str | Path,
    text_fields: list[str] | None = None,
    split_field: str | None = None,
    timestamp_field: str | None = None,
    row_id_field: str | None = None,
    key_fields: list[str] | None = None,
    group_field: str | None = None,
    min_tokens: int = 0,
    min_chars: int = 0,
    ignore_fingerprints: set[str] | None = None,
    include_snippets: bool = False,
    max_snippet_chars: int = 160,
) -> tuple[list[Record], SourceSummary]:
    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    row_iter, file_format = iter_rows(source_path)
    source_digest = compute_file_digest(source_path)
    excluded_fields = {
        field
        for field in (split_field, timestamp_field, row_id_field, group_field)
        if field
    }
    fields_seen: set[str] = set()
    records: list[Record] = []
    split_counts: dict[str, int] = {}
    filtered_records = 0
    ignored = ignore_fingerprints or set()
    for index, row in enumerate(row_iter):
        values = {str(key): value for key, value in row.items()}
        fields_seen.update(values)
        selected_fields = (
            text_fields
            if text_fields is not None
            else [field for field in sorted(values) if field not in excluded_fields]
        )
        text = combine_text(values, selected_fields)
        fingerprint = fingerprint_text(text) if text else ""
        token_count = len(text.split()) if text else 0
        key_text = combine_text(values, key_fields) if key_fields else ""
        key_fingerprint = fingerprint_text(key_text) if key_text else ""
        eligible = bool(text) and token_count >= min_tokens and len(text) >= min_chars
        if eligible and fingerprint in ignored:
            eligible = False
        if not eligible:
            filtered_records += 1
        split = split_value(values, split_field)
        if split:
            split_counts[split] = split_counts.get(split, 0) + 1
        group_key = (
            clean_text(values.get(group_field)).strip() if group_field else None
        ) or None
        snippet = (
            make_snippet(values, selected_fields, max_snippet_chars)
            if include_snippets
            else ""
        )
        records.append(
            Record(
                source=str(source_path),
                index=index,
                text=text,
                fingerprint=fingerprint,
                source_digest=source_digest,
                row_key=(
                    clean_text(values.get(row_id_field)) if row_id_field else str(index)
                ),
                split=split,
                timestamp=(
                    parse_timestamp(values.get(timestamp_field))
                    if timestamp_field
                    else None
                ),
                key_text=key_text,
                key_fingerprint=key_fingerprint,
                group_key=group_key,
                snippet=snippet,
                token_count=token_count,
                text_eligible=eligible,
            )
        )
    summary = SourceSummary(
        source=str(source_path),
        format=file_format,
        records=len(records),
        fields=sorted(fields_seen),
        splits=split_counts,
        source_digest=source_digest,
        size_bytes=source_path.stat().st_size,
        row_id_field=row_id_field,
        filtered_records=filtered_records,
    )
    return records, summary
