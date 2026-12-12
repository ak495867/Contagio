from datetime import datetime

from contagio.detectors import (
    detect_benchmark_contamination,
    detect_paraphrase_leakage,
    detect_synthetic_duplication,
    detect_temporal_leakage,
    detect_train_test_overlap,
)
from contagio.models import Record
from contagio.normalize import fingerprint_text, normalize_text


def record(
    source: str,
    index: int,
    text: str,
    split: str | None = None,
    timestamp: str | None = None,
) -> Record:
    return Record(
        source=source,
        index=index,
        values={"text": text},
        text=normalize_text(text),
        fingerprint=fingerprint_text(normalize_text(text)),
        split=split,
        timestamp=datetime.fromisoformat(timestamp) if timestamp else None,
    )


def test_train_test_overlap_is_high_severity() -> None:
    findings = detect_train_test_overlap(
        [
            record("data.jsonl", 0, "same example", "train"),
            record("data.jsonl", 1, "same example", "test"),
        ],
        10,
    )
    assert findings[0].category == "train_test_overlap"
    assert findings[0].severity == "high"


def test_paraphrase_leakage_detects_similar_split_records() -> None:
    findings = detect_paraphrase_leakage(
        [
            record("data.jsonl", 0, "the small red car is fast", "train"),
            record("data.jsonl", 1, "the small red car moves fast", "test"),
        ],
        0.75,
        10,
    )
    assert findings
    assert findings[0].category == "paraphrase_leakage"


def test_temporal_leakage_detects_future_training_records() -> None:
    findings = detect_temporal_leakage(
        [
            record("data.jsonl", 0, "old", "train", "2025-01-03T00:00:00+00:00"),
            record("data.jsonl", 1, "test", "test", "2025-01-02T00:00:00+00:00"),
        ],
        10,
    )
    assert findings[0].category == "temporal_leakage"
    assert findings[0].evidence["violating_count"] == 1


def test_synthetic_duplication_detects_exact_repeats() -> None:
    findings = detect_synthetic_duplication(
        [
            record("data.jsonl", 0, "repeat"),
            record("data.jsonl", 1, "repeat"),
        ],
        0.96,
        10,
    )
    assert findings[0].category == "synthetic_duplication"
    assert findings[0].evidence["duplicate_count"] == 2


def test_benchmark_contamination_detects_exact_reference_matches() -> None:
    findings = detect_benchmark_contamination(
        [record("input.json", 0, "benchmark item")],
        [record("reference.json", 0, "benchmark item")],
        0.9,
        10,
    )
    assert findings[0].category == "benchmark_contamination"
    assert findings[0].similarity == 1.0


def test_temporal_leakage_handles_mixed_naive_and_aware_datetimes() -> None:
    findings = detect_temporal_leakage(
        [
            record("data.jsonl", 0, "train", "train", "2025-01-03T00:00:00"),
            record("data.jsonl", 1, "test", "test", "2025-01-02T00:00:00+00:00"),
        ],
        10,
    )
    assert len(findings) == 1
    assert findings[0].category == "temporal_leakage"


def test_synthetic_duplication_skips_cross_split_overlap() -> None:
    findings = detect_synthetic_duplication(
        [
            record("data.jsonl", 0, "shared example", "train"),
            record("data.jsonl", 1, "shared example", "test"),
        ],
        0.96,
        10,
    )
    assert findings == []


def test_synthetic_duplication_clusters_across_sources_within_same_split() -> None:
    findings = detect_synthetic_duplication(
        [
            record("train_a.jsonl", 0, "repeated prompt", "train"),
            record("train_b.jsonl", 2, "repeated prompt", "train"),
        ],
        0.96,
        10,
    )
    assert len(findings) == 1
    assert findings[0].source == "train_a.jsonl"
    assert findings[0].record_indices == [0]
    assert findings[0].related_source == "train_b.jsonl"
    assert findings[0].related_indices == [2]
    assert findings[0].evidence["sources"] == ["train_a.jsonl", "train_b.jsonl"]
