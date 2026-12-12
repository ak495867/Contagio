from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any

_whitespace = re.compile(r"\s+")
_nonword = re.compile(r"[^a-z0-9\s]")
_WORD_CATEGORIES = {"L", "M", "N"}


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    if type(value).__name__ in {"NaTType", "NAType"}:
        return True
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isnan(value)


def clean_text(value: Any) -> str:
    if _is_missing_scalar(value):
        return ""
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    return str(value)


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", clean_text(value)).casefold()
    if text.isascii():
        cleaned = _nonword.sub(" ", text)
    else:
        cleaned = "".join(
            char if unicodedata.category(char)[0] in _WORD_CATEGORIES else " "
            for char in text
        )
    return _whitespace.sub(" ", cleaned).strip()


def combine_text(values: dict[str, Any], fields: list[str] | None = None) -> str:
    selected = list(values) if fields is None else fields
    parts = [normalize_text(values.get(field)) for field in selected]
    return " ".join(part for part in parts if part)


def make_snippet(
    values: dict[str, Any],
    fields: list[str] | None = None,
    max_chars: int = 160,
) -> str:
    if max_chars <= 0:
        return ""
    selected = list(values) if fields is None else fields
    parts = [
        _whitespace.sub(" ", clean_text(values.get(field))).strip()
        for field in selected
    ]
    joined = " | ".join(part for part in parts if part)
    if len(joined) <= max_chars:
        return joined
    if max_chars <= 3:
        return joined[:max_chars]
    return f"{joined[: max_chars - 3].rstrip()}..."


def fingerprint_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def parse_timestamp(value: Any) -> datetime | None:
    if value == "" or _is_missing_scalar(value):
        return None
    if isinstance(value, datetime):
        if hasattr(value, "to_pydatetime"):
            value = value.to_pydatetime()
            if type(value).__name__ == "NaTType":
                return None
        return ensure_utc(value)
    text = clean_text(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return ensure_utc(parsed)
    except ValueError:
        return None


def split_value(values: dict[str, Any], field: str | None) -> str | None:
    if not field or field not in values:
        return None
    value = clean_text(values[field]).strip().lower()
    return value or None
