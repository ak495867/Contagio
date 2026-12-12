from contagio.matching import (
    MatchingStats,
    approximate_matches,
    cluster_records,
    containment_matches,
    exact_matches,
    token_shingles,
)
from contagio.models import Record
from contagio.normalize import fingerprint_text, normalize_text
from contagio.similarity import batch_similarities, similarity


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


def test_similarity_modes_and_batch_scoring() -> None:
    prompt = "what is the capital of france"
    wrapped = f"system prompt follow rules {prompt} answer carefully"
    assert similarity(prompt, wrapped, mode="partial") == 1.0
    assert similarity(prompt, wrapped, mode="max") == 1.0
    rights = [wrapped if idx == 17 else f"unrelated text {idx}" for idx in range(20)]
    hits = batch_similarities(prompt, rights, threshold=0.9, mode="partial")
    assert hits == [(17, 1.0)]


def test_char_shingles_recover_short_paraphrases_without_token_shingle_overlap() -> None:
    left = [record("test.jsonl", 0, "the quick brown fox jumps high")]
    right = [record("train.jsonl", 0, "a fast brown fox leaps high")]
    without_chars = approximate_matches(left, right, threshold=0.6, shingle_size=3)
    with_chars = approximate_matches(
        left, right, threshold=0.6, shingle_size=3, char_shingle_size=4
    )
    assert without_chars == []
    assert len(with_chars) == 1


def test_containment_matches_and_max_bucket_size() -> None:
    left = [
        record("bench.jsonl", 0, "compute the exact eigenvalue of matrix"),
    ]
    right = [
        record(
            "train.jsonl",
            0,
            "instruction please compute the exact eigenvalue of matrix before returning",
        ),
        record("train.jsonl", 1, "completely different topic"),
    ]
    stats = MatchingStats()
    hits = containment_matches(left, right, ngram_size=4, min_containment=0.8, stats=stats)
    assert len(hits) == 1
    assert hits[0][2] == 1.0
    assert stats.ngram_candidates == 1

    bucket_records = [
        record("train.jsonl", idx, "common shared phrase across rows") for idx in range(4)
    ]
    skipped = approximate_matches(
        [record("test.jsonl", 0, "common shared phrase across rows")],
        bucket_records,
        threshold=0.8,
        shingle_size=2,
        max_bucket_size=2,
    )
    assert skipped == []


def test_similarity_fallback_without_rapidfuzz(monkeypatch) -> None:
    from contagio import similarity as sim_mod

    monkeypatch.setattr(sim_mod, "_HAS_RAPIDFUZZ", False)
    assert sim_mod.ratio("alpha", "alpha") == 100.0
    assert sim_mod.similarity("brown fox", "the quick brown fox", mode="partial") == 1.0
    assert (
        sim_mod.similarity("bown fox", "the quick brown fox", mode="partial") > 0.8
    )
    assert sim_mod.similarity("red car fast", "fast car red", mode="token_set") == 1.0
    assert sim_mod.batch_similarities("red car", ["fast car red"], 0.8, mode="token_set") == [
        (0, 1.0)
    ]
