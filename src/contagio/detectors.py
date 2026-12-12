from __future__ import annotations

from collections import defaultdict

from .embeddings import semantic_matches
from .matching import MatchingStats, approximate_matches, cluster_records, exact_matches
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


def _is_train(record: Record) -> bool:
    return bool(record.split and record.split in TRAIN_LABELS)


def _is_test(record: Record) -> bool:
    return bool(record.split and record.split in TEST_LABELS)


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


def _split_bucket(record: Record) -> str:
    if _is_train(record):
        return "train"
    if _is_test(record):
        return "test"
    return record.split or ""


def detect_train_test_overlap(
    records: list[Record],
    maximum: int,
    stats: MatchingStats | None = None,
) -> list[Finding]:
    findings: list[Finding] = []
    train = [record for record in records if _is_train(record)]
    test = [record for record in records if _is_test(record)]
    if not train or not test:
        return findings
    for test_record, train_record in exact_matches(test, train, stats):
        findings.append(
            Finding(
                category="train_test_overlap",
                severity="high",
                message="An identical normalized record appears in train and evaluation splits.",
                source=test_record.source,
                record_indices=[test_record.index],
                related_source=train_record.source,
                related_indices=[train_record.index],
                similarity=1.0,
                evidence={
                    "split": test_record.split,
                    "related_split": train_record.split,
                },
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
) -> list[Finding]:
    findings: list[Finding] = []
    train = [record for record in records if _is_train(record)]
    test = [record for record in records if _is_test(record)]
    if not train or not test:
        return findings
    for test_record, train_record, score in approximate_matches(
        test,
        train,
        threshold,
        stats=stats,
        shingle_size=shingle_size,
        max_bucket_size=max_bucket_size,
    ):
        if test_record.fingerprint == train_record.fingerprint:
            continue
        findings.append(
            Finding(
                category="paraphrase_leakage",
                severity="medium",
                message="A high-similarity record crosses the train and evaluation split boundary.",
                source=test_record.source,
                record_indices=[test_record.index],
                related_source=train_record.source,
                related_indices=[train_record.index],
                similarity=round(score, 6),
                evidence={
                    "split": test_record.split,
                    "related_split": train_record.split,
                    "threshold": threshold,
                },
                provenance=_pair_provenance(test_record, train_record),
            )
        )
        if _limit(findings, maximum):
            return findings
    return findings


def detect_temporal_leakage(
    records: list[Record],
    maximum: int,
) -> list[Finding]:
    findings: list[Finding] = []
    train = [record for record in records if _is_train(record) and record.timestamp]
    test = [record for record in records if _is_test(record) and record.timestamp]
    if not train or not test:
        return findings
    earliest_test = min(
        ensure_utc(record.timestamp) for record in test if record.timestamp
    )
    violating_train = [
        record
        for record in train
        if record.timestamp and ensure_utc(record.timestamp) >= earliest_test
    ]
    if not violating_train:
        return findings
    grouped: dict[str, list[Record]] = defaultdict(list)
    for record in violating_train:
        grouped[record.source].append(record)
    for source, source_records in grouped.items():
        findings.append(
            Finding(
                category="temporal_leakage",
                severity="high",
                message="Training records occur at or after the earliest evaluation timestamp.",
                source=source,
                record_indices=[record.index for record in source_records[:maximum]],
                evidence={
                    "earliest_test_timestamp": earliest_test.isoformat(),
                    "violating_count": len(source_records),
                    "violating_row_keys": [
                        record.row_key for record in source_records[:maximum]
                    ],
                },
                provenance={
                    "source_digest": source_records[0].source_digest,
                    "records": [
                        _provenance(record) for record in source_records[:maximum]
                    ],
                },
            )
        )
    return findings[:maximum]


def detect_synthetic_duplication(
    records: list[Record],
    threshold: float,
    maximum: int,
    stats: MatchingStats | None = None,
    max_bucket_size: int = 200,
    shingle_size: int = 3,
) -> list[Finding]:
    findings: list[Finding] = []
    by_split: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_split[_split_bucket(record)].append(record)
    for split_bucket in sorted(by_split):
        clusters = cluster_records(
            by_split[split_bucket],
            threshold,
            stats=stats,
            shingle_size=shingle_size,
            max_bucket_size=max_bucket_size,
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
                    evidence={
                        "cluster_size": len(cluster),
                        "duplicate_count": len(cluster) if exact else 0,
                        "cluster_type": (
                            "exact_or_near_duplicate" if exact else "near_duplicate"
                        ),
                        "threshold": threshold,
                        "split": split_bucket or None,
                        "sources": sources,
                    },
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
) -> list[Finding]:
    findings: list[Finding] = []
    exact_pairs = exact_matches(records, references, stats)
    exact_keys = {(left.source, left.index) for left, _ in exact_pairs}
    for record, reference in exact_pairs:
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
                evidence={"reference": reference.source},
                provenance=_pair_provenance(record, reference),
            )
        )
        if _limit(findings, maximum):
            return findings
    for record, reference, score in approximate_matches(
        records,
        references,
        threshold,
        stats=stats,
        shingle_size=shingle_size,
        max_bucket_size=max_bucket_size,
    ):
        if (record.source, record.index) in exact_keys:
            continue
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
                evidence={"reference": reference.source, "threshold": threshold},
                provenance=_pair_provenance(record, reference),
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
) -> list[Finding]:
    findings: list[Finding] = []
    train = [record for record in records if _is_train(record)]
    test = [record for record in records if _is_test(record)]
    if not train or not test:
        return findings
    for match in semantic_matches(
        test,
        train,
        model_name=model_name,
        threshold=threshold,
        top_k=top_k,
        stats=stats,
        batch_size=batch_size,
    ):
        if match.left.fingerprint == match.right.fingerprint:
            continue
        findings.append(
            Finding(
                category="semantic_leakage",
                severity="medium",
                message="An embedding-near record crosses the train and evaluation split boundary.",
                source=match.left.source,
                record_indices=[match.left.index],
                related_source=match.right.source,
                related_indices=[match.right.index],
                similarity=round(match.score, 6),
                evidence={
                    "model": model_name,
                    "threshold": threshold,
                    "top_k": top_k,
                    "rank": match.rank,
                    "split": match.left.split,
                    "related_split": match.right.split,
                },
                provenance=_pair_provenance(match.left, match.right),
            )
        )
        if _limit(findings, maximum):
            return findings
    return findings


def detect_semantic_benchmark_contamination(
    records: list[Record],
    references: list[Record],
    model_name: str,
    threshold: float,
    top_k: int,
    maximum: int,
    stats: MatchingStats | None = None,
    batch_size: int = 64,
) -> list[Finding]:
    findings: list[Finding] = []
    for match in semantic_matches(
        records,
        references,
        model_name=model_name,
        threshold=threshold,
        top_k=top_k,
        stats=stats,
        batch_size=batch_size,
    ):
        if match.left.fingerprint == match.right.fingerprint:
            continue
        findings.append(
            Finding(
                category="semantic_benchmark_contamination",
                severity="medium",
                message="An embedding-near record matches a supplied benchmark reference dataset.",
                source=match.left.source,
                record_indices=[match.left.index],
                related_source=match.right.source,
                related_indices=[match.right.index],
                similarity=round(match.score, 6),
                evidence={
                    "model": model_name,
                    "threshold": threshold,
                    "top_k": top_k,
                    "rank": match.rank,
                    "reference": match.right.source,
                },
                provenance=_pair_provenance(match.left, match.right),
            )
        )
        if _limit(findings, maximum):
            return findings
    return findings
