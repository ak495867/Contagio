from datetime import datetime

from contagio.detectors import (
    detect_benchmark_contamination,
    detect_ngram_contamination,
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
    key_text: str = "",
    group_key: str | None = None,
    snippet: str = "",
) -> Record:
    normalized = normalize_text(text)
    normalized_key = normalize_text(key_text) if key_text else ""
    return Record(
        source=source,
        index=index,
        values={"text": text},
        text=normalized,
        fingerprint=fingerprint_text(normalized),
        split=split,
        timestamp=(
            datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            if timestamp
            else None
        ),
        key_text=normalized_key,
        key_fingerprint=fingerprint_text(normalized_key) if normalized_key else "",
        group_key=group_key,
        snippet=snippet,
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


def test_key_field_overlap_and_snippets() -> None:
    findings = detect_train_test_overlap(
        [
            record(
                "data.jsonl",
                0,
                "what is two plus two four",
                "train",
                key_text="what is two plus two",
                snippet="what is two plus two | four",
            ),
            record(
                "data.jsonl",
                1,
                "what is two plus two five",
                "test",
                key_text="what is two plus two",
                snippet="what is two plus two | five",
            ),
        ],
        10,
        include_snippets=True,
    )
    assert len(findings) == 1
    assert findings[0].evidence["match_scope"] == "key_fields"
    assert findings[0].evidence["left_snippet"] == "what is two plus two | five"
    assert findings[0].evidence["right_snippet"] == "what is two plus two | four"


def test_grouped_temporal_leakage_catches_per_entity_future_training() -> None:
    findings = detect_temporal_leakage(
        [
            record("data.jsonl", 0, "u1 test", "test", "2025-01-01T00:00:00Z", group_key="u1"),
            record("data.jsonl", 1, "u1 train", "train", "2024-12-31T00:00:00Z", group_key="u1"),
            record("data.jsonl", 2, "u2 test", "test", "2025-01-05T00:00:00Z", group_key="u2"),
            record("data.jsonl", 3, "u2 train", "train", "2025-01-06T00:00:00Z", group_key="u2"),
        ],
        10,
    )
    assert len(findings) == 1
    assert findings[0].evidence["group_key"] == "u2"
    assert findings[0].record_indices == [3]


def test_ngram_and_benchmark_split_filtering() -> None:
    bench_prompt = "solve the quadratic equation for all real roots"
    findings = detect_ngram_contamination(
        [
            record("train.jsonl", 0, f"prefix {bench_prompt} suffix", "train"),
            record("test.jsonl", 0, f"other {bench_prompt} tail", "test"),
        ],
        [record("ref.jsonl", 0, bench_prompt)],
        ngram_size=5,
        threshold=0.8,
        maximum=10,
        benchmark_splits={"train"},
    )
    assert len(findings) == 1
    assert findings[0].source == "train.jsonl"
    assert findings[0].evidence["scope"] == "benchmark"
    assert findings[0].evidence["split"] == "train"


def test_benchmark_contamination_detects_approximate_matches() -> None:
    findings = detect_benchmark_contamination(
        [record("train.jsonl", 0, "the small red car moves quickly", "train")],
        [record("ref.jsonl", 0, "the small red car moves fast")],
        threshold=0.75,
        maximum=10,
        shingle_size=2,
    )
    assert len(findings) == 1
    assert findings[0].severity == "medium"
    assert findings[0].evidence["split"] == "train"
