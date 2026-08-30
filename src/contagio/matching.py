from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations

from .models import Record
from .similarity import similarity


@dataclass(slots=True)
class MatchingStats:
    exact_candidates: int = 0
    approximate_candidates: int = 0
    approximate_comparisons: int = 0
    semantic_candidates: int = 0
    clusters: int = 0
    clustered_records: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "exact_candidates": self.exact_candidates,
            "approximate_candidates": self.approximate_candidates,
            "approximate_comparisons": self.approximate_comparisons,
            "semantic_candidates": self.semantic_candidates,
            "clusters": self.clusters,
            "clustered_records": self.clustered_records,
        }


def token_shingles(text: str, size: int = 3) -> set[str]:
    tokens = text.split()
    if not tokens:
        return set()
    if len(tokens) <= size:
        return {" ".join(tokens)}
    return {
        " ".join(tokens[index : index + size])
        for index in range(len(tokens) - size + 1)
    }


def build_fingerprint_index(records: Iterable[Record]) -> dict[str, list[Record]]:
    index: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        if record.fingerprint:
            index[record.fingerprint].append(record)
    return dict(index)


def build_shingle_index(
    records: Iterable[Record], shingle_size: int = 3
) -> dict[str, list[Record]]:
    index: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        for shingle in token_shingles(record.text, shingle_size):
            index[shingle].append(record)
    return dict(index)


def exact_matches(
    left: Iterable[Record],
    right: Iterable[Record],
    stats: MatchingStats | None = None,
) -> list[tuple[Record, Record]]:
    right_index = build_fingerprint_index(right)
    pairs: list[tuple[Record, Record]] = []
    for record in left:
        for match in right_index.get(record.fingerprint, []):
            pairs.append((record, match))
            if stats:
                stats.exact_candidates += 1
    return pairs


def approximate_matches(
    left: Iterable[Record],
    right: Iterable[Record],
    threshold: float,
    stats: MatchingStats | None = None,
    shingle_size: int = 3,
    max_bucket_size: int = 200,
) -> list[tuple[Record, Record, float]]:
    right_records = list(right)
    shingle_index = build_shingle_index(right_records, shingle_size)
    candidates: dict[tuple[str, int, str, int], tuple[Record, Record]] = {}
    for record in left:
        buckets: set[str] = set()
        for shingle in token_shingles(record.text, shingle_size):
            bucket = shingle_index.get(shingle, [])
            if len(bucket) <= max_bucket_size:
                buckets.update(shingle for shingle in [shingle])
        bucket_records: dict[tuple[str, int], Record] = {}
        for shingle in buckets:
            for match in shingle_index.get(shingle, []):
                bucket_records[(match.source, match.index)] = match
        for match in bucket_records.values():
            key = (record.source, record.index, match.source, match.index)
            candidates[key] = (record, match)
    if stats:
        stats.approximate_candidates += len(candidates)
    matches: list[tuple[Record, Record, float]] = []
    for record, match in candidates.values():
        if stats:
            stats.approximate_comparisons += 1
        score = similarity(record.text, match.text)
        if score >= threshold:
            matches.append((record, match, score))
    return matches


class UnionFind:
    def __init__(self, keys: Iterable[tuple[str, int]]) -> None:
        self.parent = {key: key for key in keys}
        self.size = {key: 1 for key in self.parent}

    def find(self, key: tuple[str, int]) -> tuple[str, int]:
        parent = self.parent[key]
        if parent != key:
            self.parent[key] = self.find(parent)
        return self.parent[key]

    def union(self, left: tuple[str, int], right: tuple[str, int]) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]


def cluster_records(
    records: list[Record],
    threshold: float,
    stats: MatchingStats | None = None,
    shingle_size: int = 3,
    max_bucket_size: int = 200,
) -> list[list[Record]]:
    if not records:
        return []
    matches = approximate_matches(
        records,
        records,
        threshold,
        stats=stats,
        shingle_size=shingle_size,
        max_bucket_size=max_bucket_size,
    )
    keys = [(record.source, record.index) for record in records]
    union_find = UnionFind(keys)
    for left, right, _ in matches:
        if left.source != right.source or left.index != right.index:
            union_find.union((left.source, left.index), (right.source, right.index))
    grouped: dict[tuple[str, int], list[Record]] = defaultdict(list)
    for record in records:
        grouped[union_find.find((record.source, record.index))].append(record)
    clusters = [group for group in grouped.values() if len(group) > 1]
    if stats:
        stats.clusters += len(clusters)
        stats.clustered_records += sum(len(group) for group in clusters)
    return clusters


def pairwise_blocks(
    records: list[Record], block_size: int = 1000
) -> Iterable[list[Record]]:
    for start in range(0, len(records), block_size):
        yield records[start : start + block_size]


def count_unique_pairs(records: list[Record]) -> int:
    return sum(1 for _ in combinations(records, 2))
