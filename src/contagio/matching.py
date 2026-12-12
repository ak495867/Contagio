from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from .models import Record
from .similarity import batch_similarities


@dataclass(slots=True)
class MatchingStats:
    exact_candidates: int = 0
    approximate_candidates: int = 0
    approximate_comparisons: int = 0
    semantic_candidates: int = 0
    ngram_candidates: int = 0
    clusters: int = 0
    clustered_records: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "exact_candidates": self.exact_candidates,
            "approximate_candidates": self.approximate_candidates,
            "approximate_comparisons": self.approximate_comparisons,
            "semantic_candidates": self.semantic_candidates,
            "ngram_candidates": self.ngram_candidates,
            "clusters": self.clusters,
            "clustered_records": self.clustered_records,
        }


def _record_text(record: Record, use_key: bool = False) -> str:
    return record.key_text if use_key else record.text


def _record_fingerprint(record: Record, use_key: bool = False) -> str:
    return record.key_fingerprint if use_key else record.fingerprint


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


def char_shingles(text: str, size: int = 4) -> set[str]:
    if size <= 0 or not text:
        return set()
    compact = " ".join(text.split())
    if not compact:
        return set()
    if len(compact) <= size:
        return {compact}
    return {compact[index : index + size] for index in range(len(compact) - size + 1)}


def record_shingles(
    text: str, shingle_size: int = 3, char_shingle_size: int = 0
) -> set[str]:
    tokens = token_shingles(text, shingle_size)
    if char_shingle_size <= 0:
        return tokens
    shingles = {f"t:{item}" for item in tokens}
    shingles.update(f"c:{item}" for item in char_shingles(text, char_shingle_size))
    return shingles


def build_fingerprint_index(
    records: Iterable[Record], use_key: bool = False
) -> dict[str, list[Record]]:
    index: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        if not record.text_eligible:
            continue
        fingerprint = _record_fingerprint(record, use_key=use_key)
        if fingerprint:
            index[fingerprint].append(record)
    return dict(index)


def build_shingle_index(
    records: Iterable[Record],
    shingle_size: int = 3,
    char_shingle_size: int = 0,
    use_key: bool = False,
) -> dict[str, list[Record]]:
    index: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        if not record.text_eligible:
            continue
        text = _record_text(record, use_key=use_key)
        if not text:
            continue
        for shingle in record_shingles(text, shingle_size, char_shingle_size):
            index[shingle].append(record)
    return dict(index)


def exact_matches(
    left: Iterable[Record],
    right: Iterable[Record],
    stats: MatchingStats | None = None,
    use_key: bool = False,
) -> list[tuple[Record, Record]]:
    right_index = build_fingerprint_index(right, use_key=use_key)
    pairs: list[tuple[Record, Record]] = []
    for record in left:
        if not record.text_eligible:
            continue
        fingerprint = _record_fingerprint(record, use_key=use_key)
        if not fingerprint:
            continue
        for match in right_index.get(fingerprint, []):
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
    symmetric: bool = False,
    similarity_mode: str = "ratio",
    char_shingle_size: int = 0,
    use_key: bool = False,
) -> list[tuple[Record, Record, float]]:
    right_records = [
        record
        for record in right
        if record.text_eligible and _record_text(record, use_key=use_key)
    ]
    if not right_records:
        return []
    shingle_index = build_shingle_index(
        right_records,
        shingle_size=shingle_size,
        char_shingle_size=char_shingle_size,
        use_key=use_key,
    )
    seen_pairs: set[tuple[str, int, str, int]] = set()
    matches: list[tuple[Record, Record, float]] = []
    for record in left:
        if not record.text_eligible:
            continue
        left_text = _record_text(record, use_key=use_key)
        if not left_text:
            continue
        buckets: set[str] = set()
        for shingle in record_shingles(left_text, shingle_size, char_shingle_size):
            bucket = shingle_index.get(shingle, [])
            if len(bucket) <= max_bucket_size:
                buckets.add(shingle)
        candidate_list: list[Record] = []
        for shingle in buckets:
            for match in shingle_index.get(shingle, []):
                if symmetric and (record.source, record.index) >= (
                    match.source,
                    match.index,
                ):
                    continue
                pair_key = (record.source, record.index, match.source, match.index)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                candidate_list.append(match)
        if not candidate_list:
            continue
        if stats:
            stats.approximate_candidates += len(candidate_list)
            stats.approximate_comparisons += len(candidate_list)
        right_texts = [_record_text(match, use_key=use_key) for match in candidate_list]
        for idx, score in batch_similarities(
            left_text, right_texts, threshold, mode=similarity_mode
        ):
            matches.append((record, candidate_list[idx], score))
    return matches


def containment_matches(
    left: Iterable[Record],
    right: Iterable[Record],
    ngram_size: int,
    min_containment: float,
    stats: MatchingStats | None = None,
    max_bucket_size: int = 200,
    use_key: bool = False,
) -> list[tuple[Record, Record, float, int]]:
    if ngram_size < 1:
        return []
    right_ngrams: dict[tuple[str, int], set[str]] = {}
    ngram_index: dict[str, list[Record]] = defaultdict(list)
    for record in right:
        if not record.text_eligible:
            continue
        tokens = _record_text(record, use_key=use_key).split()
        if len(tokens) < ngram_size:
            continue
        shingles = {
            " ".join(tokens[index : index + ngram_size])
            for index in range(len(tokens) - ngram_size + 1)
        }
        right_ngrams[(record.source, record.index)] = shingles
        for shingle in shingles:
            ngram_index[shingle].append(record)
    if not ngram_index:
        return []
    seen_pairs: set[tuple[str, int, str, int]] = set()
    results: list[tuple[Record, Record, float, int]] = []
    for record in left:
        if not record.text_eligible:
            continue
        tokens = _record_text(record, use_key=use_key).split()
        if len(tokens) < ngram_size:
            continue
        left_shingles = {
            " ".join(tokens[index : index + ngram_size])
            for index in range(len(tokens) - ngram_size + 1)
        }
        candidate_list: list[Record] = []
        for shingle in left_shingles:
            bucket = ngram_index.get(shingle, [])
            if len(bucket) > max_bucket_size:
                continue
            for match in bucket:
                pair_key = (record.source, record.index, match.source, match.index)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                candidate_list.append(match)
        if stats:
            stats.ngram_candidates += len(candidate_list)
        for match in candidate_list:
            match_shingles = right_ngrams[(match.source, match.index)]
            shared = len(left_shingles & match_shingles)
            if not shared:
                continue
            containment = shared / min(len(left_shingles), len(match_shingles))
            if containment >= min_containment:
                results.append((record, match, containment, shared))
    return results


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
    similarity_mode: str = "ratio",
    char_shingle_size: int = 0,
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
        symmetric=True,
        similarity_mode=similarity_mode,
        char_shingle_size=char_shingle_size,
    )
    keys = [(record.source, record.index) for record in records]
    union_find = UnionFind(keys)
    for left, right, _ in matches:
        union_find.union((left.source, left.index), (right.source, right.index))
    grouped: dict[tuple[str, int], list[Record]] = defaultdict(list)
    for record in records:
        grouped[union_find.find((record.source, record.index))].append(record)
    clusters = [
        sorted(group, key=lambda item: (item.source, item.index))
        for group in grouped.values()
        if len(group) > 1
    ]
    clusters.sort(key=lambda group: (group[0].source, group[0].index))
    if stats:
        stats.clusters += len(clusters)
        stats.clustered_records += sum(len(group) for group in clusters)
    return clusters
