from __future__ import annotations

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
