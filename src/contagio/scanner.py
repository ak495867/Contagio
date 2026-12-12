from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .detectors import (
    TEST_LABELS,
    TRAIN_LABELS,
    detect_benchmark_contamination,
    detect_ngram_contamination,
    detect_paraphrase_leakage,
    detect_semantic_benchmark_contamination,
    detect_semantic_leakage,
    detect_synthetic_duplication,
    detect_temporal_leakage,
    detect_train_test_overlap,
)
from .loaders import expand_input_paths, load_records
from .matching import MatchingStats
from .models import Finding, Record, ScanReport, SourceSummary, count_findings_by

_SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}


@dataclass(slots=True)
class ScanOptions:
    text_fields: list[str] | None = None
    split_field: str | None = None
    timestamp_field: str | None = None
    row_id_field: str | None = None
    key_fields: list[str] | None = None
    group_field: str | None = None
    train_labels: list[str] | None = None
    test_labels: list[str] | None = None
    min_tokens: int = 0
    min_chars: int = 0
    ignore_fingerprints: list[str] | None = None
    paraphrase_threshold: float = 0.9
    duplicate_threshold: float = 0.96
    benchmark_threshold: float = 0.9
    similarity_mode: str = "ratio"
    max_findings: int = 1000
    shingle_size: int = 3
    char_shingle_size: int = 0
    max_bucket_size: int = 200
    ngram_size: int | None = None
    containment_threshold: float = 0.5
    benchmark_splits: list[str] | None = None
    semantic_model: str | None = None
    semantic_threshold: float = 0.82
    semantic_top_k: int = 5
    semantic_batch_size: int = 64
    semantic_cache_dir: str | None = None
    include_snippets: bool = False
    max_snippet_chars: int = 160

    def to_dict(self) -> dict:
        return asdict(self)


def _infer_split(
    record: Record,
    train_labels: set[str],
    test_labels: set[str],
) -> None:
    if record.split:
        return
    stem = Path(record.source).stem.lower().replace("-", "_")
    tokens = set(stem.split("_"))
    if tokens & train_labels:
        record.split = "train"
    elif tokens & test_labels:
        record.split = "test"


def _load_group(
    paths: list[str],
    options: ScanOptions,
    train_labels: set[str],
    test_labels: set[str],
) -> tuple[list[Record], list[SourceSummary]]:
    expanded = expand_input_paths(paths)
    records: list[Record] = []
    summaries: list[SourceSummary] = []
    ignore_set = set(options.ignore_fingerprints or [])
    for path in expanded:
        loaded, summary = load_records(
            path,
            text_fields=options.text_fields,
            split_field=options.split_field,
            timestamp_field=options.timestamp_field,
            row_id_field=options.row_id_field,
            key_fields=options.key_fields,
            group_field=options.group_field,
            min_tokens=options.min_tokens,
            min_chars=options.min_chars,
            ignore_fingerprints=ignore_set,
            include_snippets=options.include_snippets,
            max_snippet_chars=options.max_snippet_chars,
        )
        for record in loaded:
            existing_split = record.split
            _infer_split(record, train_labels, test_labels)
            if not existing_split and record.split:
                summary.splits[record.split] = summary.splits.get(record.split, 0) + 1
        records.extend(loaded)
        summaries.append(summary)
    return records, summaries


def _compute_contamination_metrics(
    records: list[Record],
    references: list[Record],
    findings: list[Finding],
    train_labels: set[str],
    test_labels: set[str],
) -> dict[str, object]:
    train_count = sum(1 for r in records if r.split in train_labels)
    test_count = sum(1 for r in records if r.split in test_labels)
    filtered_count = sum(1 for r in records if not r.text_eligible)
    contaminated_test_keys: set[tuple[str, int]] = set()
    benchmark_keys: set[tuple[str, int]] = set()
    for finding in findings:
        if finding.category in {
            "train_test_overlap",
            "paraphrase_leakage",
            "semantic_leakage",
        } or (
            finding.category == "ngram_contamination"
            and finding.evidence.get("scope") == "train_test"
        ):
            for idx in finding.record_indices:
                contaminated_test_keys.add((finding.source, idx))
        if finding.category in {
            "benchmark_contamination",
            "semantic_benchmark_contamination",
        } or (
            finding.category == "ngram_contamination"
            and finding.evidence.get("scope") == "benchmark"
        ):
            for idx in finding.record_indices:
                benchmark_keys.add((finding.source, idx))
    test_rate = len(contaminated_test_keys) / test_count if test_count else 0.0
    benchmark_rate = (
        len(benchmark_keys) / len(records) if references and records else 0.0
    )
    return {
        "train_records": train_count,
        "test_records": test_count,
        "filtered_records": filtered_count,
        "contaminated_test_records": len(contaminated_test_keys),
        "test_contamination_rate": round(test_rate, 6),
        "benchmark_contaminated_records": len(benchmark_keys),
        "benchmark_contamination_rate": round(benchmark_rate, 6),
    }


def _prioritize_findings(findings: list[Finding], max_findings: int) -> list[Finding]:
    ordered = sorted(
        findings,
        key=lambda item: (
            -_SEVERITY_RANK.get(item.severity, 0),
            -(item.similarity if item.similarity is not None else 0.0),
            item.category,
            item.source,
            tuple(item.record_indices),
        ),
    )
    return ordered[:max_findings]


def scan(
    input_paths: list[str],
    reference_paths: list[str] | None = None,
    options: ScanOptions | None = None,
    progress: Callable[[str], None] | None = None,
) -> ScanReport:
    started_at = time.perf_counter()
    effective_options = options or ScanOptions()
    train_labels = TRAIN_LABELS | {
        label.strip().lower() for label in (effective_options.train_labels or []) if label
    }
    test_labels = TEST_LABELS | {
        label.strip().lower() for label in (effective_options.test_labels or []) if label
    }
    benchmark_splits = (
        {
            label.strip().lower()
            for label in effective_options.benchmark_splits
            if label.strip()
        }
        if effective_options.benchmark_splits
        else None
    )
    if progress:
        progress("Loading input and reference datasets...")
    load_start = time.perf_counter()
    records, summaries = _load_group(
        input_paths, effective_options, train_labels, test_labels
    )
    references, _ = _load_group(
        reference_paths or [], effective_options, train_labels, test_labels
    )
    load_seconds = time.perf_counter() - load_start
    matching_start = time.perf_counter()
    findings: list[Finding] = []
    matching_stats = MatchingStats()
    cap = effective_options.max_findings
    if progress:
        progress("Running exact, temporal, and benchmark checks...")
    findings.extend(
        detect_train_test_overlap(
            records,
            cap,
            stats=matching_stats,
            train_labels=train_labels,
            test_labels=test_labels,
            include_snippets=effective_options.include_snippets,
        )
    )
    findings.extend(
        detect_temporal_leakage(
            records,
            cap,
            train_labels=train_labels,
            test_labels=test_labels,
            include_snippets=effective_options.include_snippets,
        )
    )
    if references:
        findings.extend(
            detect_benchmark_contamination(
                records,
                references,
                effective_options.benchmark_threshold,
                cap,
                stats=matching_stats,
                max_bucket_size=effective_options.max_bucket_size,
                shingle_size=effective_options.shingle_size,
                similarity_mode=effective_options.similarity_mode,
                char_shingle_size=effective_options.char_shingle_size,
                benchmark_splits=benchmark_splits,
                include_snippets=effective_options.include_snippets,
            )
        )
    if effective_options.ngram_size:
        if progress:
            progress("Running n-gram containment checks...")
        findings.extend(
            detect_ngram_contamination(
                records,
                references,
                ngram_size=effective_options.ngram_size,
                threshold=effective_options.containment_threshold,
                maximum=cap,
                stats=matching_stats,
                max_bucket_size=effective_options.max_bucket_size,
                train_labels=train_labels,
                test_labels=test_labels,
                benchmark_splits=benchmark_splits,
                include_snippets=effective_options.include_snippets,
            )
        )
    if progress:
        progress("Running paraphrase and duplication clustering...")
    findings.extend(
        detect_paraphrase_leakage(
            records,
            effective_options.paraphrase_threshold,
            cap,
            stats=matching_stats,
            max_bucket_size=effective_options.max_bucket_size,
            shingle_size=effective_options.shingle_size,
            similarity_mode=effective_options.similarity_mode,
            char_shingle_size=effective_options.char_shingle_size,
            train_labels=train_labels,
            test_labels=test_labels,
            include_snippets=effective_options.include_snippets,
        )
    )
    findings.extend(
        detect_synthetic_duplication(
            records,
            effective_options.duplicate_threshold,
            cap,
            stats=matching_stats,
            max_bucket_size=effective_options.max_bucket_size,
            shingle_size=effective_options.shingle_size,
            similarity_mode=effective_options.similarity_mode,
            char_shingle_size=effective_options.char_shingle_size,
            train_labels=train_labels,
            test_labels=test_labels,
            include_snippets=effective_options.include_snippets,
        )
    )
    matching_seconds = time.perf_counter() - matching_start
    semantic_seconds = 0.0
    if effective_options.semantic_model:
        if progress:
            progress(
                f"Running semantic matching with {effective_options.semantic_model}..."
            )
        semantic_start = time.perf_counter()
        embedding_cache: dict[str, np.ndarray] = {}
        findings.extend(
            detect_semantic_leakage(
                records,
                effective_options.semantic_model,
                effective_options.semantic_threshold,
                effective_options.semantic_top_k,
                cap,
                stats=matching_stats,
                batch_size=effective_options.semantic_batch_size,
                cache=embedding_cache,
                cache_dir=effective_options.semantic_cache_dir,
                train_labels=train_labels,
                test_labels=test_labels,
                include_snippets=effective_options.include_snippets,
            )
        )
        if references:
            findings.extend(
                detect_semantic_benchmark_contamination(
                    records,
                    references,
                    effective_options.semantic_model,
                    effective_options.semantic_threshold,
                    effective_options.semantic_top_k,
                    cap,
                    stats=matching_stats,
                    batch_size=effective_options.semantic_batch_size,
                    cache=embedding_cache,
                    cache_dir=effective_options.semantic_cache_dir,
                    benchmark_splits=benchmark_splits,
                    include_snippets=effective_options.include_snippets,
                )
            )
        semantic_seconds = time.perf_counter() - semantic_start
    prioritized = _prioritize_findings(findings, cap)
    total_seconds = time.perf_counter() - started_at
    metrics = {
        "input_records": len(records),
        "reference_records": len(references),
        "finding_count": len(prioritized),
        "total_detected_findings": len(findings),
        "finding_counts": count_findings_by(prioritized, "category"),
        "severity_counts": count_findings_by(prioritized, "severity"),
        "matching": matching_stats.to_dict(),
        "contamination": _compute_contamination_metrics(
            records, references, findings, train_labels, test_labels
        ),
        "timings": {
            "load_seconds": round(load_seconds, 6),
            "matching_seconds": round(matching_seconds, 6),
            "semantic_seconds": round(semantic_seconds, 6),
            "total_seconds": round(total_seconds, 6),
        },
    }
    return ScanReport.create(
        inputs=summaries,
        findings=prioritized,
        metrics=metrics,
        configuration=effective_options.to_dict(),
        version=__version__,
    )
