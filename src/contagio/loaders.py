from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from .models import Record, SourceSummary
from .normalize import (
    clean_text,
    combine_text,
    fingerprint_text,
    parse_timestamp,
    split_value,
)

SUPPORTED_FORMATS = {".json", ".jsonl", ".ndjson", ".csv", ".parquet"}


def detect_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_FORMATS))
        raise ValueError(
            f"Unsupported file format: {suffix or '<none>'}. Supported formats: {supported}"
        )
    return "jsonl" if suffix in {".jsonl", ".ndjson"} else suffix[1:]


def read_rows(path: Path) -> tuple[list[dict[str, Any]], str]:
    file_format = detect_format(path)
    if file_format == "jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                value = line.strip()
                if not value:
                    continue
                parsed = json.loads(value)
                if not isinstance(parsed, dict):
                    raise ValueError(f"{path}:{line_number} must contain a JSON object")
                rows.append(parsed)
        return rows, file_format
    if file_format == "json":
        with path.open("r", encoding="utf-8") as handle:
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
        return parsed, file_format
    if file_format == "csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle)), file_format
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("Parquet support requires pandas and pyarrow") from exc
    frame = pd.read_parquet(path)
    return frame.to_dict(orient="records"), file_format


def load_records(
    path: str | Path,
    text_fields: list[str] | None = None,
    split_field: str | None = None,
    timestamp_field: str | None = None,
    row_id_field: str | None = None,
) -> tuple[list[Record], SourceSummary]:
    source_path = Path(path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    rows, file_format = read_rows(source_path)
    source_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    fields = sorted({str(key) for row in rows for key in row})
    records = []
    split_counts: dict[str, int] = {}
    excluded_fields = {
        field for field in (split_field, timestamp_field, row_id_field) if field
    }
    selected_fields = text_fields or [
        field for field in fields if field not in excluded_fields
    ]
    for index, row in enumerate(rows):
        values = {str(key): value for key, value in row.items()}
        text = combine_text(values, selected_fields)
        split = split_value(values, split_field)
        if split:
            split_counts[split] = split_counts.get(split, 0) + 1
        records.append(
            Record(
                source=str(source_path),
                index=index,
                values=values,
                text=text,
                fingerprint=fingerprint_text(text) if text else "",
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
            )
        )
    summary = SourceSummary(
        source=str(source_path),
        format=file_format,
        records=len(records),
        fields=fields,
        splits=split_counts,
        source_digest=source_digest,
        size_bytes=source_path.stat().st_size,
        row_id_field=row_id_field,
    )
    return records, summary
