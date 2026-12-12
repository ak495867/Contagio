from contagio.matching import (
    MatchingStats,
    approximate_matches,
    cluster_records,
    exact_matches,
    token_shingles,
)
from contagio.models import Record
from contagio.normalize import fingerprint_text, normalize_text


def record(source: str, index: int, text: str) -> Record:
    normalized = normalize_text(text)
    return Record(
        source=source,
        index=index,
        values={"text": text},
        text=normalized,
        fingerprint=fingerprint_text(normalized),
        source_digest=f"digest-{source}",
        row_key=f"row-{index}",
    )


def test_token_shingles_are_bounded_and_deterministic() -> None:
    assert token_shingles("one two three four", 2) == {
        "one two",
        "two three",
        "three four",
    }
    assert token_shingles("one", 3) == {"one"}


def test_exact_matching_uses_fingerprint_index() -> None:
    stats = MatchingStats()
    pairs = exact_matches(
        [record("left", 0, "same")],
        [record("right", 1, "same"), record("right", 2, "other")],
        stats,
    )
    assert len(pairs) == 1
    assert stats.exact_candidates == 1


def test_approximate_matching_uses_shared_shingle_candidates() -> None:
    stats = MatchingStats()
    matches = approximate_matches(
        [record("left", 0, "the small red car moves quickly")],
        [
            record("right", 1, "the small red car moves fast"),
            record("right", 2, "unrelated words"),
        ],
        0.7,
        stats,
        shingle_size=2,
    )
    assert matches
    assert matches[0][1].index == 1
    assert stats.approximate_candidates == 1
    assert stats.approximate_comparisons == 1


def test_clustering_connects_near_duplicate_records() -> None:
    stats = MatchingStats()
    clusters = cluster_records(
        [
            record("source", 0, "the small red car moves quickly"),
            record("source", 1, "the small red car moves fast"),
            record("source", 2, "completely unrelated text"),
        ],
        0.7,
        stats,
        shingle_size=2,
    )
    assert [[item.index for item in cluster] for cluster in clusters] == [[0, 1]]
    assert stats.approximate_candidates == 1
    assert stats.approximate_comparisons == 1
    assert stats.clusters == 1
    assert stats.clustered_records == 2


def test_clustering_across_sources_avoids_symmetric_rework() -> None:
    stats = MatchingStats()
    clusters = cluster_records(
        [
            record("b.jsonl", 1, "the small red car moves fast"),
            record("a.jsonl", 0, "the small red car moves quickly"),
        ],
        0.7,
        stats,
        shingle_size=2,
    )
    assert [[(item.source, item.index) for item in cluster] for cluster in clusters] == [
        [("a.jsonl", 0), ("b.jsonl", 1)]
    ]
    assert stats.approximate_candidates == 1
    assert stats.approximate_comparisons == 1
