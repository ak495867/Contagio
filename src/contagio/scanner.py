from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from . import __version__
from .detectors import (
    detect_benchmark_contamination,
    detect_paraphrase_leakage,
    detect_semantic_benchmark_contamination,
    detect_semantic_leakage,
    detect_synthetic_duplication,
    detect_temporal_leakage,
    detect_train_test_overlap,
)
from .loaders import load_records
from .matching import MatchingStats
from .models import Finding, Record, ScanReport, SourceSummary


@dataclass(slots=True)
class ScanOptions:
    text_fields: list[str] | None = None
    split_field: str | None = None
    timestamp_field: str | None = None
    row_id_field: str | None = None
    paraphrase_threshold: float = 0.9
    duplicate_threshold: float = 0.96
    benchmark_threshold: float = 0.9
    max_findings: int = 1000
    shingle_size: int = 3
    max_bucket_size: int = 200
    semantic_model: str | None = None
    semantic_threshold: float = 0.82
    semantic_top_k: int = 5
    semantic_batch_size: int = 64

    def to_dict(self) -> dict:
        return asdict(self)


def _infer_split(record: Record) -> None:
    if record.split:
        return
    stem = Path(record.source).stem.lower().replace("-", "_")
    tokens = set(stem.split("_"))
    if tokens & {"train", "training"}:
        record.split = "train"
    elif tokens & {
        "test",
        "testing",
        "eval",
        "evaluation",
        "valid",
        "validation",
        "dev",
    }:
        record.split = "test"


def _load_group(
    paths: list[str], options: ScanOptions
) -> tuple[list[Record], list[SourceSummary]]:
    records: list[Record] = []
    summaries: list[SourceSummary] = []
    for path in paths:
        loaded, summary = load_records(
            path,
            text_fields=options.text_fields,
            split_field=options.split_field,
            timestamp_field=options.timestamp_field,
            row_id_field=options.row_id_field,
        )
        for record in loaded:
            _infer_split(record)
        records.extend(loaded)
        summaries.append(summary)
    return records, summaries


def scan(
    input_paths: list[str],
    reference_paths: list[str] | None = None,
    options: ScanOptions | None = None,
) -> ScanReport:
    effective_options = options or ScanOptions()
    records, summaries = _load_group(input_paths, effective_options)
    references, _ = _load_group(reference_paths or [], effective_options)
    findings: list[Finding] = []
    matching_stats = MatchingStats()
    findings.extend(
        detect_train_test_overlap(
            records,
            effective_options.max_findings,
            stats=matching_stats,
            max_bucket_size=effective_options.max_bucket_size,
        )
    )
    remaining = effective_options.max_findings - len(findings)
    if remaining > 0:
        findings.extend(
            detect_paraphrase_leakage(
                records,
                effective_options.paraphrase_threshold,
                remaining,
                stats=matching_stats,
                max_bucket_size=effective_options.max_bucket_size,
                shingle_size=effective_options.shingle_size,
            )
        )
    remaining = effective_options.max_findings - len(findings)
    if remaining > 0:
        findings.extend(detect_temporal_leakage(records, remaining))
    remaining = effective_options.max_findings - len(findings)
    if remaining > 0:
        findings.extend(
            detect_synthetic_duplication(
                records,
                effective_options.duplicate_threshold,
                remaining,
                stats=matching_stats,
                max_bucket_size=effective_options.max_bucket_size,
                shingle_size=effective_options.shingle_size,
            )
        )
    remaining = effective_options.max_findings - len(findings)
    if references and remaining > 0:
        findings.extend(
            detect_benchmark_contamination(
                records,
                references,
                effective_options.benchmark_threshold,
                remaining,
                stats=matching_stats,
                max_bucket_size=effective_options.max_bucket_size,
                shingle_size=effective_options.shingle_size,
            )
        )
    if effective_options.semantic_model:
        remaining = effective_options.max_findings - len(findings)
        if remaining > 0:
            findings.extend(
                detect_semantic_leakage(
                    records,
                    effective_options.semantic_model,
                    effective_options.semantic_threshold,
                    effective_options.semantic_top_k,
                    remaining,
                    stats=matching_stats,
                    batch_size=effective_options.semantic_batch_size,
                )
            )
        remaining = effective_options.max_findings - len(findings)
        if references and remaining > 0:
            findings.extend(
                detect_semantic_benchmark_contamination(
                    records,
                    references,
                    effective_options.semantic_model,
                    effective_options.semantic_threshold,
                    effective_options.semantic_top_k,
                    remaining,
                    stats=matching_stats,
                    batch_size=effective_options.semantic_batch_size,
                )
            )
    metrics = {
        "input_records": len(records),
        "reference_records": len(references),
        "finding_count": len(findings),
        "finding_counts": _count_categories(findings),
        "severity_counts": _count_severities(findings),
        "matching": matching_stats.to_dict(),
    }
    return ScanReport.create(
        inputs=summaries,
        findings=findings,
        metrics=metrics,
        configuration=effective_options.to_dict(),
        version=__version__,
    )


def _count_categories(findings: list[Finding]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding.category] = counts.get(finding.category, 0) + 1
    return counts


def _count_severities(findings: list[Finding]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding.severity] = counts.get(finding.severity, 0) + 1
    return counts
