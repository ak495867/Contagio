from datetime import datetime, timezone

from contagio.normalize import (
    combine_text,
    fingerprint_text,
    normalize_text,
    parse_timestamp,
)


def test_normalize_text_collapses_punctuation_and_whitespace() -> None:
    assert normalize_text("  Hello, WORLD!  ") == "hello world"


def test_combine_text_is_deterministic_for_structured_values() -> None:
    values = {"question": "What?", "metadata": {"b": 2, "a": 1}}
    assert combine_text(values) == "what a 1 b 2"


def test_fingerprint_text_is_stable() -> None:
    assert fingerprint_text("same") == fingerprint_text("same")
    assert fingerprint_text("same") != fingerprint_text("different")


def test_parse_timestamp_accepts_iso_8601() -> None:
    assert parse_timestamp("2025-01-01T00:00:00Z") == datetime(
        2025, 1, 1, tzinfo=timezone.utc
    )
    assert parse_timestamp("not-a-date") is None
