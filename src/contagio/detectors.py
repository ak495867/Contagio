from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .embeddings import semantic_matches
from .matching import (
    MatchingStats,
    approximate_matches,
    cluster_records,
    containment_matches,
    exact_matches,
)
from .models import Finding, Record
from .normalize import ensure_utc

TRAIN_LABELS = {"train", "training"}
TEST_LABELS = {
    "test",
    "testing",
    "eval",
    "evaluation",
    "validation",
    "valid",
    "dev",
    "development",
}


def _is_train(record: Record, train_labels: set[str] | None = None) -> bool:
    labels = train_labels if train_labels is not None else TRAIN_LABELS
    return bool(record.split and record.split in labels)


def _is_test(record: Record, test_labels: set[str] | None = None) -> bool:
    labels = test_labels if test_labels is not None else TEST_LABELS
    return bool(record.split and record.split in labels)


def _limit(findings: list[Finding], maximum: int) -> bool:
    return len(findings) >= maximum


def _provenance(record: Record) -> dict[str, object]:
    return {
        "source": record.source,
        "source_digest": record.source_digest,
        "row_index": record.index,
        "row_key": record.row_key or str(record.index),
        "split": record.split,
    }


def _pair_provenance(left: Record, right: Record) -> dict[str, object]:
    return {"left": _provenance(left), "right": _provenance(right)}


def _pair_evidence(
    base: dict[str, Any],
    left: Record,
    right: Record,
    include_snippets: bool = False,
    use_key: bool = False,
) -> dict[str, Any]:
    evidence = dict(base)
    if use_key:
        evidence["match_scope"] = "key_fields"
    if include_snippets:
        if left.snippet:
            evidence["left_snippet"] = left.snippet
        if right.snippet:
            evidence["right_snippet"] = right.snippet
    return evidence


def _split_bucket(
    record: Record,
    train_labels: set[str] | None = None,
    test_labels: set[str] | None = None,
) -> str:
    if _is_train(record, train_labels):
        return "train"
    if _is_test(record, test_labels):
        return "test"
    return record.split or ""


def _scopes(records: list[Record]) -> list[bool]:
    if any(record.key_text for record in records):
        return [False, True]
    return [False]


def detect_train_test_overlap(
    records: list[Record],
    maximum: int,
    stats: MatchingStats | None = None,
    train_labels: set[str] | None = None,
    test_labels: set[str] | None = None,
    include_snippets: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    train = [record for record in records if _is_train(record, train_labels)]
    test = [record for record in records if _is_test(record, test_labels)]
    if not train or not test:
        return findings
    seen_pairs: set[tuple[str, int, str, int]] = set()
    for use_key in _scopes(records):
        for test_record, train_record in exact_matches(test, train, stats, use_key=use_key):
            pair_key = (
                test_record.source,
                test_record.index,
                train_record.source,
                train_record.index,
            )
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            findings.append(
                Finding(
                    category="train_test_overlap",
                    severity="high",
                    message=(
                        "An identical normalized record appears in train and evaluation splits."
                    ),
                    source=test_record.source,
                    record_indices=[test_record.index],
                    related_source=train_record.source,
                    related_indices=[train_record.index],
                    similarity=1.0,
                    evidence=_pair_evidence(
                        {
                            "split": test_record.split,
                            "related_split": train_record.split,
                        },
                        test_record,
                        train_record,
                        include_snippets=include_snippets,
                        use_key=use_key,
                    ),
                    provenance=_pair_provenance(test_record, train_record),
                )
            )
            if _limit(findings, maximum):
                return findings
    return findings


def detect_paraphrase_leakage(
    records: list[Record],
    threshold: float,
    maximum: int,
    stats: MatchingStats | None = None,
    max_bucket_size: int = 200,
    shingle_size: int = 3,
    similarity_mode: str = "ratio",
    char_shingle_size: int = 0,
    train_labels: set[str] | None = None,
    test_labels: set[str] | None = None,
    include_snippets: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    train = [record for record in records if _is_train(record, train_labels)]
    test = [record for record in records if _is_test(record, test_labels)]
    if not train or not test:
        return findings
    seen_pairs: set[tuple[str, int, str, int]] = set()
    for use_key in _scopes(records):
        for test_record, train_record, score in approximate_matches(
            test,
            train,
            threshold,
            stats=stats,
            shingle_size=shingle_size,
            max_bucket_size=max_bucket_size,
            similarity_mode=similarity_mode,
            char_shingle_size=char_shingle_size,
            use_key=use_key,
        ):
            left_fp = test_record.key_fingerprint if use_key else test_record.fingerprint
            right_fp = train_record.key_fingerprint if use_key else train_record.fingerprint
            if left_fp and left_fp == right_fp:
                continue
            pair_key = (
                test_record.source,
                test_record.index,
                train_record.source,
                train_record.index,
            )
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            findings.append(
                Finding(
                    category="paraphrase_leakage",
                    severity="medium",
                    message=(
                        "A high-similarity record crosses the train and evaluation split boundary."
                    ),
                    source=test_record.source,
                    record_indices=[test_record.index],
                    related_source=train_record.source,
                    related_indices=[train_record.index],
                    similarity=round(score, 6),
                    evidence=_pair_evidence(
                        {
                            "split": test_record.split,
                            "related_split": train_record.split,
                            "threshold": threshold,
                            "similarity_mode": similarity_mode,
                        },
                        test_record,
                        train_record,
                        include_snippets=include_snippets,
                        use_key=use_key,
                    ),
                    provenance=_pair_provenance(test_record, train_record),
                )
            )
            if _limit(findings, maximum):
                return findings
    return findings


def _emit_temporal_findings(
    train: list[Record],
    test: list[Record],
    maximum: int,
    group_key: str | None = None,
    include_snippets: bool = False,
) -> list[Finding]:
    earliest_test = min(
        ensure_utc(record.timestamp) for record in test if record.timestamp
    )
    violating_train = [
        record
        for record in train
        if record.timestamp and ensure_utc(record.timestamp) >= earliest_test
    ]
    if not violating_train:
        return []
    grouped: dict[str, list[Record]] = defaultdict(list)
    for record in violating_train:
        grouped[record.source].append(record)
    findings: list[Finding] = []
    for source, source_records in grouped.items():
        latest_train = max(
            ensure_utc(record.timestamp) for record in source_records if record.timestamp
        )
        evidence: dict[str, Any] = {
            "earliest_test_timestamp": earliest_test.isoformat(),
            "latest_train_timestamp": latest_train.isoformat(),
            "violating_count": len(source_records),
            "violating_row_keys": [
                record.row_key for record in source_records[:maximum]
            ],
        }
        if group_key is not None:
            evidence["group_key"] = group_key
        if include_snippets:
            snippets = [record.snippet for record in source_records[:maximum] if record.snippet]
            if snippets:
                evidence["snippets"] = snippets
        findings.append(
            Finding(
                category="temporal_leakage",
                severity="high",
                message="Training records occur at or after the earliest evaluation timestamp.",
                source=source,
                record_indices=[record.index for record in source_records[:maximum]],
                evidence=evidence,
                provenance={
                    "source_digest": source_records[0].source_digest,
                    "records": [
                        _provenance(record) for record in source_records[:maximum]
                    ],
                },
            )
        )
        if _limit(findings, maximum):
            return findings
    return findings


def detect_temporal_leakage(
    records: list[Record],
    maximum: int,
    train_labels: set[str] | None = None,
    test_labels: set[str] | None = None,
    include_snippets: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    train = [
        record for record in records if _is_train(record, train_labels) and record.timestamp
    ]
    test = [
        record for record in records if _is_test(record, test_labels) and record.timestamp
    ]
    if not train or not test:
        return findings
    has_groups = any(record.group_key is not None for record in train + test)
    if not has_groups:
        return _emit_temporal_findings(
            train, test, maximum, include_snippets=include_snippets
        )
    train_by_group: dict[str, list[Record]] = defaultdict(list)
    test_by_group: dict[str, list[Record]] = defaultdict(list)
    for record in train:
        if record.group_key is not None:
            train_by_group[record.group_key].append(record)
    for record in test:
        if record.group_key is not None:
            test_by_group[record.group_key].append(record)
    for group_key in sorted(set(train_by_group) & set(test_by_group)):
        findings.extend(
            _emit_temporal_findings(
                train_by_group[group_key],
                test_by_group[group_key],
                maximum - len(findings),
                group_key=group_key,
                include_snippets=include_snippets,
            )
        )
        if _limit(findings, maximum):
            return findings[:maximum]
    return findings


def detect_synthetic_duplication(
    records: list[Record],
    threshold: float,
    maximum: int,
    stats: MatchingStats | None = None,
    max_bucket_size: int = 200,
    shingle_size: int = 3,
    similarity_mode: str = "ratio",
    char_shingle_size: int = 0,
    train_labels: set[str] | None = None,
    test_labels: set[str] | None = None,
    include_snippets: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    by_split: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_split[_split_bucket(record, train_labels, test_labels)].append(record)
    for split_bucket in sorted(by_split):
        clusters = cluster_records(
            by_split[split_bucket],
            threshold,
            stats=stats,
            shingle_size=shingle_size,
            max_bucket_size=max_bucket_size,
            similarity_mode=similarity_mode,
            char_shingle_size=char_shingle_size,
        )
        for cluster in clusters:
            fingerprints = [record.fingerprint for record in cluster if record.fingerprint]
            exact = len(fingerprints) > 1 and len(set(fingerprints)) < len(fingerprints)
            sources = sorted({record.source for record in cluster})
            primary_source = cluster[0].source
            if len(sources) == 1:
                record_indices = [record.index for record in cluster]
                related_source = None
                related_indices: list[int] = []
                message = "A normalized record cluster repeats within the same dataset source."
                provenance: dict[str, object] = {
                    "source_digest": cluster[0].source_digest,
                    "records": [_provenance(record) for record in cluster],
                }
            else:
                other_sources = [
                    source for source in sources if source != primary_source
                ]
                record_indices = [
                    record.index
                    for record in cluster
                    if record.source == primary_source
                ]
                related_source = other_sources[0] if len(other_sources) == 1 else None
                related_indices = (
                    [
                        record.index
                        for record in cluster
                        if record.source == related_source
                    ]
                    if related_source is not None
                    else []
                )
                message = (
                    "A normalized record cluster repeats across multiple dataset sources."
                )
                provenance = {
                    "source_digests": sorted(
                        {record.source_digest for record in cluster}
                    ),
                    "records": [_provenance(record) for record in cluster],
                }
            evidence: dict[str, Any] = {
                "cluster_size": len(cluster),
                "duplicate_count": len(cluster) if exact else 0,
                "cluster_type": (
                    "exact_or_near_duplicate" if exact else "near_duplicate"
                ),
                "threshold": threshold,
                "split": split_bucket or None,
                "sources": sources,
            }
            if include_snippets:
                snippets = [record.snippet for record in cluster if record.snippet]
                if snippets:
                    evidence["snippets"] = snippets
            findings.append(
                Finding(
                    category="synthetic_duplication",
                    severity="medium" if exact else "low",
                    message=message,
                    source=primary_source,
                    record_indices=record_indices,
                    related_source=related_source,
                    related_indices=related_indices,
                    similarity=1.0 if exact else threshold,
                    evidence=evidence,
                    provenance=provenance,
                )
            )
            if _limit(findings, maximum):
                return findings
    return findings


def detect_benchmark_contamination(
    records: list[Record],
    references: list[Record],
    threshold: float,
    maximum: int,
    stats: MatchingStats | None = None,
    max_bucket_size: int = 200,
    shingle_size: int = 3,
    similarity_mode: str = "ratio",
    char_shingle_size: int = 0,
    benchmark_splits: set[str] | None = None,
    include_snippets: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    candidate_records = [
        record
        for record in records
        if not benchmark_splits or record.split in benchmark_splits
    ]
    if not candidate_records or not references:
        return findings
    exact_pairs_seen: set[tuple[str, int, str, int]] = set()
    exact_left_keys: set[tuple[str, int]] = set()
    for use_key in _scopes(candidate_records):
        for record, reference in exact_matches(
            candidate_records, references, stats, use_key=use_key
        ):
            pair_key = (record.source, record.index, reference.source, reference.index)
            if pair_key in exact_pairs_seen:
                continue
            exact_pairs_seen.add(pair_key)
            exact_left_keys.add((record.source, record.index))
            base_evidence: dict[str, Any] = {"reference": reference.source}
            if record.split:
                base_evidence["split"] = record.split
            findings.append(
                Finding(
                    category="benchmark_contamination",
                    severity="high",
                    message="A record exactly matches a supplied benchmark reference dataset.",
                    source=record.source,
                    record_indices=[record.index],
                    related_source=reference.source,
                    related_indices=[reference.index],
                    similarity=1.0,
                    evidence=_pair_evidence(
                        base_evidence,
                        record,
                        reference,
                        include_snippets=include_snippets,
                        use_key=use_key,
                    ),
                    provenance=_pair_provenance(record, reference),
                )
            )
            if _limit(findings, maximum):
                return findings
    approx_pairs_seen: set[tuple[str, int, str, int]] = set()
    for use_key in _scopes(candidate_records):
        for record, reference, score in approximate_matches(
            candidate_records,
            references,
            threshold,
            stats=stats,
            shingle_size=shingle_size,
            max_bucket_size=max_bucket_size,
            similarity_mode=similarity_mode,
            char_shingle_size=char_shingle_size,
            use_key=use_key,
        ):
            if (record.source, record.index) in exact_left_keys:
                continue
            pair_key = (record.source, record.index, reference.source, reference.index)
            if pair_key in approx_pairs_seen:
                continue
            approx_pairs_seen.add(pair_key)
            base_evidence = {"reference": reference.source, "threshold": threshold}
            if record.split:
                base_evidence["split"] = record.split
            if similarity_mode != "ratio":
                base_evidence["similarity_mode"] = similarity_mode
            findings.append(
                Finding(
                    category="benchmark_contamination",
                    severity="medium",
                    message="A record is highly similar to a supplied benchmark reference dataset.",
                    source=record.source,
                    record_indices=[record.index],
                    related_source=reference.source,
                    related_indices=[reference.index],
                    similarity=round(score, 6),
                    evidence=_pair_evidence(
                        base_evidence,
                        record,
                        reference,
                        include_snippets=include_snippets,
                        use_key=use_key,
                    ),
                    provenance=_pair_provenance(record, reference),
                )
            )
            if _limit(findings, maximum):
                return findings
    return findings


def _emit_ngram_findings(
    left: list[Record],
    right: list[Record],
    ngram_size: int,
    threshold: float,
    maximum: int,
    scope: str,
    stats: MatchingStats | None = None,
    max_bucket_size: int = 200,
    include_snippets: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    seen_pairs: set[tuple[str, int, str, int]] = set()
    for use_key in _scopes(left):
        for left_rec, right_rec, containment, shared in containment_matches(
            left,
            right,
            ngram_size=ngram_size,
            min_containment=threshold,
            stats=stats,
            max_bucket_size=max_bucket_size,
            use_key=use_key,
        ):
            left_fp = left_rec.key_fingerprint if use_key else left_rec.fingerprint
            right_fp = right_rec.key_fingerprint if use_key else right_rec.fingerprint
            if left_fp and left_fp == right_fp:
                continue
            pair_key = (left_rec.source, left_rec.index, right_rec.source, right_rec.index)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            base_evidence: dict[str, Any] = {
                "scope": scope,
                "ngram_size": ngram_size,
                "matched_ngrams": shared,
                "threshold": threshold,
            }
            if left_rec.split:
                base_evidence["split"] = left_rec.split
            if right_rec.split:
                base_evidence["related_split"] = right_rec.split
            if scope == "benchmark":
                base_evidence["reference"] = right_rec.source
                message = (
                    "A record shares contiguous token n-grams with a benchmark reference."
                )
            else:
                message = (
                    "A record shares contiguous token n-grams across train and evaluation splits."
                )
            findings.append(
                Finding(
                    category="ngram_contamination",
                    severity="high" if containment >= 0.8 else "medium",
                    message=message,
                    source=left_rec.source,
                    record_indices=[left_rec.index],
                    related_source=right_rec.source,
                    related_indices=[right_rec.index],
                    similarity=round(containment, 6),
                    evidence=_pair_evidence(
                        base_evidence,
                        left_rec,
                        right_rec,
                        include_snippets=include_snippets,
                        use_key=use_key,
                    ),
                    provenance=_pair_provenance(left_rec, right_rec),
                )
            )
            if _limit(findings, maximum):
                return findings
    return findings


def detect_ngram_contamination(
    records: list[Record],
    references: list[Record],
    ngram_size: int,
    threshold: float,
    maximum: int,
    stats: MatchingStats | None = None,
    max_bucket_size: int = 200,
    train_labels: set[str] | None = None,
    test_labels: set[str] | None = None,
    benchmark_splits: set[str] | None = None,
    include_snippets: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    train = [record for record in records if _is_train(record, train_labels)]
    test = [record for record in records if _is_test(record, test_labels)]
    if train and test:
        findings.extend(
            _emit_ngram_findings(
                test,
                train,
                ngram_size=ngram_size,
                threshold=threshold,
                maximum=maximum,
                scope="train_test",
                stats=stats,
                max_bucket_size=max_bucket_size,
                include_snippets=include_snippets,
            )
        )
    remaining = maximum - len(findings)
    if references and remaining > 0:
        candidate_records = [
            record
            for record in records
            if not benchmark_splits or record.split in benchmark_splits
        ]
        if candidate_records:
            findings.extend(
                _emit_ngram_findings(
                    candidate_records,
                    references,
                    ngram_size=ngram_size,
                    threshold=threshold,
                    maximum=remaining,
                    scope="benchmark",
                    stats=stats,
                    max_bucket_size=max_bucket_size,
                    include_snippets=include_snippets,
                )
            )
    return findings[:maximum]


def _detect_semantic_pairs(
    left: list[Record],
    right: list[Record],
    category: str,
    message: str,
    model_name: str,
    threshold: float,
    top_k: int,
    maximum: int,
    stats: MatchingStats | None = None,
    batch_size: int = 64,
    cache: dict[str, np.ndarray] | None = None,
    cache_dir: str | None = None,
    include_snippets: bool = False,
    is_benchmark: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    seen_pairs: set[tuple[str, int, str, int]] = set()
    for use_key in _scopes(left):
        for match in semantic_matches(
            left,
            right,
            model_name=model_name,
            threshold=threshold,
            top_k=top_k,
            stats=stats,
            batch_size=batch_size,
            cache=cache,
            cache_dir=cache_dir,
            use_key=use_key,
        ):
            left_fp = match.left.key_fingerprint if use_key else match.left.fingerprint
            right_fp = match.right.key_fingerprint if use_key else match.right.fingerprint
            if left_fp and left_fp == right_fp:
                continue
            pair_key = (
                match.left.source,
                match.left.index,
                match.right.source,
                match.right.index,
            )
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            base_evidence: dict[str, Any] = {
                "model": model_name,
                "threshold": threshold,
                "top_k": top_k,
                "rank": match.rank,
            }
            if is_benchmark:
                base_evidence["reference"] = match.right.source
                if match.left.split:
                    base_evidence["split"] = match.left.split
            else:
                base_evidence["split"] = match.left.split
                base_evidence["related_split"] = match.right.split
            findings.append(
                Finding(
                    category=category,
                    severity="medium",
                    message=message,
                    source=match.left.source,
                    record_indices=[match.left.index],
                    related_source=match.right.source,
                    related_indices=[match.right.index],
                    similarity=round(match.score, 6),
                    evidence=_pair_evidence(
                        base_evidence,
                        match.left,
                        match.right,
                        include_snippets=include_snippets,
                        use_key=use_key,
                    ),
                    provenance=_pair_provenance(match.left, match.right),
                )
            )
            if _limit(findings, maximum):
                return findings
    return findings


def detect_semantic_leakage(
    records: list[Record],
    model_name: str,
    threshold: float,
    top_k: int,
    maximum: int,
    stats: MatchingStats | None = None,
    batch_size: int = 64,
    cache: dict[str, np.ndarray] | None = None,
    cache_dir: str | None = None,
    train_labels: set[str] | None = None,
    test_labels: set[str] | None = None,
    include_snippets: bool = False,
) -> list[Finding]:
    train = [record for record in records if _is_train(record, train_labels)]
    test = [record for record in records if _is_test(record, test_labels)]
    if not train or not test:
        return []
    return _detect_semantic_pairs(
        left=test,
        right=train,
        category="semantic_leakage",
        message="An embedding-near record crosses the train and evaluation split boundary.",
        model_name=model_name,
        threshold=threshold,
        top_k=top_k,
        maximum=maximum,
        stats=stats,
        batch_size=batch_size,
        cache=cache,
        cache_dir=cache_dir,
        include_snippets=include_snippets,
        is_benchmark=False,
    )


def detect_semantic_benchmark_contamination(
    records: list[Record],
    references: list[Record],
    model_name: str,
    threshold: float,
    top_k: int,
    maximum: int,
    stats: MatchingStats | None = None,
    batch_size: int = 64,
    cache: dict[str, np.ndarray] | None = None,
    cache_dir: str | None = None,
    benchmark_splits: set[str] | None = None,
    include_snippets: bool = False,
) -> list[Finding]:
    candidate_records = [
        record
        for record in records
        if not benchmark_splits or record.split in benchmark_splits
    ]
    if not candidate_records or not references:
        return []
    return _detect_semantic_pairs(
        left=candidate_records,
        right=references,
        category="semantic_benchmark_contamination",
        message="An embedding-near record matches a supplied benchmark reference dataset.",
        model_name=model_name,
        threshold=threshold,
        top_k=top_k,
        maximum=maximum,
        stats=stats,
        batch_size=batch_size,
        cache=cache,
        cache_dir=cache_dir,
        include_snippets=include_snippets,
        is_benchmark=True,
    )
