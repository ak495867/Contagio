from __future__ import annotations

import numpy as np

SIMILARITY_MODES = {"ratio", "partial", "token_set", "max"}

try:
    from rapidfuzz import fuzz as _rf_fuzz
    from rapidfuzz import process as _rf_process

    _HAS_RAPIDFUZZ = True
except ImportError:
    from difflib import SequenceMatcher

    _HAS_RAPIDFUZZ = False


def _fallback_ratio(left: str, right: str) -> float:
    return SequenceMatcher(None, left, right).ratio() * 100.0


def _fallback_partial_ratio(left: str, right: str) -> float:
    short, long = (left, right) if len(left) <= len(right) else (right, left)
    if not short:
        return 0.0
    if short in long:
        return 100.0
    window = len(short)
    best = 0.0
    for start in range(len(long) - window + 1):
        score = SequenceMatcher(None, short, long[start : start + window]).ratio() * 100.0
        if score > best:
            best = score
    return best


def _fallback_token_set_ratio(left: str, right: str) -> float:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    shared = " ".join(sorted(left_tokens & right_tokens))
    left_diff = " ".join(sorted(left_tokens - right_tokens))
    right_diff = " ".join(sorted(right_tokens - left_tokens))
    combined_left = f"{shared} {left_diff}".strip()
    combined_right = f"{shared} {right_diff}".strip()
    return max(
        _fallback_ratio(shared, combined_left),
        _fallback_ratio(shared, combined_right),
        _fallback_ratio(combined_left, combined_right),
    )


def _scorer(mode: str):
    if mode not in SIMILARITY_MODES:
        supported = ", ".join(sorted(SIMILARITY_MODES))
        raise ValueError(f"Unsupported similarity mode: {mode}. Supported: {supported}")
    if _HAS_RAPIDFUZZ:
        mapping = {
            "ratio": _rf_fuzz.ratio,
            "partial": _rf_fuzz.partial_ratio,
            "token_set": _rf_fuzz.token_set_ratio,
        }
        return mapping.get(mode)
    mapping = {
        "ratio": _fallback_ratio,
        "partial": _fallback_partial_ratio,
        "token_set": _fallback_token_set_ratio,
    }
    return mapping.get(mode)


def ratio(left: str, right: str) -> float:
    if not _HAS_RAPIDFUZZ:
        return _fallback_ratio(left, right)
    return float(_rf_fuzz.ratio(left, right))


def similarity(left: str, right: str, mode: str = "ratio") -> float:
    if mode not in SIMILARITY_MODES:
        supported = ", ".join(sorted(SIMILARITY_MODES))
        raise ValueError(f"Unsupported similarity mode: {mode}. Supported: {supported}")
    if not left or not right:
        return 0.0
    if mode == "max":
        return max(similarity(left, right, "ratio"), similarity(left, right, "partial"))
    scorer = _scorer(mode)
    return float(scorer(left, right)) / 100.0


def batch_similarities(
    left: str,
    rights: list[str],
    threshold: float,
    mode: str = "ratio",
) -> list[tuple[int, float]]:
    if mode not in SIMILARITY_MODES:
        supported = ", ".join(sorted(SIMILARITY_MODES))
        raise ValueError(f"Unsupported similarity mode: {mode}. Supported: {supported}")
    if not left or not rights:
        return []
    if _HAS_RAPIDFUZZ and len(rights) >= 16 and mode in {"ratio", "partial", "token_set"}:
        scorer = _scorer(mode)
        cutoff = max(0.0, threshold * 100.0 - 1e-6)
        row = _rf_process.cdist(
            [left],
            rights,
            scorer=scorer,
            score_cutoff=cutoff,
            workers=-1,
            dtype=np.float64,
        )[0]
        matches: list[tuple[int, float]] = []
        for idx, raw_score in enumerate(row):
            score = float(raw_score) / 100.0
            if score >= threshold:
                matches.append((idx, score))
        return matches
    results: list[tuple[int, float]] = []
    for idx, right in enumerate(rights):
        score = similarity(left, right, mode=mode)
        if score >= threshold:
            results.append((idx, score))
    return results
