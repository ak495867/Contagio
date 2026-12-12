from datetime import datetime, timezone

import pytest

from contagio.normalize import (
    combine_text,
    fingerprint_text,
    normalize_text,
    parse_timestamp,
)


def test_normalize_text_collapses_punctuation_and_whitespace() -> None:
    assert normalize_text("  Hello, WORLD!  ") == "hello world"


def test_normalize_text_preserves_unicode_and_canonicalizes_accents() -> None:
    assert normalize_text("Café, naïve!") == normalize_text("cafe\u0301 nai\u0308ve")
    assert normalize_text("Café, naïve!") == "café naïve"
    assert normalize_text("東京、テスト。") == "東京 テスト"
    assert normalize_text("नमस्ते, दुनिया!") == "नमस्ते दुनिया"
    assert normalize_text("Straße") == normalize_text("STRASSE")


def test_combine_text_is_deterministic_for_structured_values() -> None:
    values = {"question": "What?", "metadata": {"b": 2, "a": 1}}
    assert combine_text(values) == "what a 1 b 2"
    assert combine_text(values, []) == ""


def test_fingerprint_text_is_stable() -> None:
    assert fingerprint_text("same") == fingerprint_text("same")
    assert fingerprint_text("same") != fingerprint_text("different")


def test_parse_timestamp_accepts_iso_8601() -> None:
    assert parse_timestamp("2025-01-01T00:00:00Z") == datetime(
        2025, 1, 1, tzinfo=timezone.utc
    )
    assert parse_timestamp(datetime(2025, 1, 1, 12, 30)) == datetime(
        2025, 1, 1, 12, 30, tzinfo=timezone.utc
    )
    assert parse_timestamp(float("nan")) is None
    assert parse_timestamp("not-a-date") is None


def test_parse_timestamp_ignores_pandas_nat() -> None:
    pd = pytest.importorskip("pandas")
    assert parse_timestamp(pd.NaT) is None
    assert parse_timestamp(pd.Timestamp("2025-01-01T00:00:00")) == datetime(
        2025, 1, 1, tzinfo=timezone.utc
    )
