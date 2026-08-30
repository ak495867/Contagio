from __future__ import annotations

from collections.abc import Iterable, Iterator

try:
    from rapidfuzz.fuzz import ratio
except ImportError:
    from difflib import SequenceMatcher

    def ratio(left: str, right: str) -> float:
        return SequenceMatcher(None, left, right).ratio() * 100


def similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return float(ratio(left, right)) / 100.0


def candidate_pairs(
    left: list, right: list | None = None
) -> Iterator[tuple[object, object]]:
    if right is None:
        for index, first in enumerate(left):
            for second in left[index + 1 :]:
                yield first, second
        return
    for first in left:
        for second in right:
            yield first, second


def group_by_fingerprint(records: Iterable) -> dict[str, list]:
    groups: dict[str, list] = {}
    for record in records:
        if record.fingerprint:
            groups.setdefault(record.fingerprint, []).append(record)
    return groups
