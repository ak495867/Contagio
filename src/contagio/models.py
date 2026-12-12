from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(slots=True)
class Record:
    source: str
    index: int
    values: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    fingerprint: str = ""
    source_digest: str = ""
    row_key: str = ""
    split: str | None = None
    timestamp: datetime | None = None
    key_text: str = ""
    key_fingerprint: str = ""
    group_key: str | None = None
    snippet: str = ""
    token_count: int = 0
    text_eligible: bool = True

    def __post_init__(self) -> None:
        if not self.token_count and self.text:
            self.token_count = len(self.text.split())


@dataclass(slots=True)
class Finding:
    category: str
    severity: str
    message: str
    source: str
    record_indices: list[int] = field(default_factory=list)
    related_source: str | None = None
    related_indices: list[int] = field(default_factory=list)
    similarity: float | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SourceSummary:
    source: str
    format: str
    records: int
    fields: list[str]
    splits: dict[str, int]
    source_digest: str = ""
    size_bytes: int = 0
    row_id_field: str | None = None
    filtered_records: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ScanReport:
    tool: str
    version: str
    generated_at: str
    inputs: list[SourceSummary]
    findings: list[Finding]
    metrics: dict[str, Any]
    configuration: dict[str, Any]

    @classmethod
    def create(
        cls,
        inputs: list[SourceSummary],
        findings: list[Finding],
        metrics: dict[str, Any],
        configuration: dict[str, Any],
        version: str,
    ) -> ScanReport:
        return cls(
            tool="contagio",
            version=version,
            generated_at=datetime.now(timezone.utc).isoformat(),
            inputs=inputs,
            findings=findings,
            metrics=metrics,
            configuration=configuration,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "version": self.version,
            "generated_at": self.generated_at,
            "inputs": [item.to_dict() for item in self.inputs],
            "findings": [item.to_dict() for item in self.findings],
            "metrics": self.metrics,
            "configuration": self.configuration,
        }

    def counts_by_category(self) -> dict[str, int]:
        return count_findings_by(self.findings, "category")


def count_findings_by(findings: list[Finding], attribute: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for finding in findings:
        value = str(getattr(finding, attribute))
        counts[value] = counts.get(value, 0) + 1
    return counts
