from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from typing import Any

_whitespace = re.compile(r"\s+")
_nonword = re.compile(r"[^a-z0-9\s]")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    return str(value)


def normalize_text(value: Any) -> str:
    text = clean_text(value).lower()
    text = _nonword.sub(" ", text)
    return _whitespace.sub(" ", text).strip()


def combine_text(values: dict[str, Any], fields: list[str] | None = None) -> str:
    selected = fields or list(values)
    parts = [normalize_text(values.get(field)) for field in selected]
    return " ".join(part for part in parts if part)


def fingerprint_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_timestamp(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value
    text = clean_text(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def split_value(values: dict[str, Any], field: str | None) -> str | None:
    if not field or field not in values:
        return None
    value = clean_text(values[field]).strip().lower()
    return value or None
