from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .matching import MatchingStats
from .models import Record
from .normalize import fingerprint_text


@dataclass(slots=True)
class SemanticMatch:
    left: Record
    right: Record
    score: float
    rank: int


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Semantic embeddings require the optional dependency sentence-transformers"
        ) from exc
    return SentenceTransformer(model_name)


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float32)
    if array.size == 0:
        return array
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return np.asarray(array / safe_norms, dtype=np.float32)


def encode_texts(texts: list[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    model = _load_model(model_name)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return _normalize_vectors(vectors)


def _disk_cache_path(cache_dir: Path, model_name: str, key: str) -> Path:
    digest = hashlib.sha256(f"{model_name}:{key}".encode()).hexdigest()
    return cache_dir / f"{digest}.npy"


def encode_records(
    records: list[Record],
    model_name: str,
    batch_size: int = 64,
    cache: dict[str, np.ndarray] | None = None,
    cache_dir: str | Path | None = None,
    use_key: bool = False,
) -> np.ndarray:
    if not records:
        return np.empty((0, 0), dtype=np.float32)
    memory_cache = cache if cache is not None else {}
    disk_dir = Path(cache_dir).expanduser().resolve() if cache_dir else None
    if disk_dir:
        disk_dir.mkdir(parents=True, exist_ok=True)
    record_keys: list[str] = []
    missing_keys: list[str] = []
    missing_texts: list[str] = []
    seen_missing: set[str] = set()
    for record in records:
        text = record.key_text if use_key else record.text
        key = (record.key_fingerprint if use_key else record.fingerprint) or fingerprint_text(
            text
        )
        record_keys.append(key)
        if key in memory_cache:
            continue
        if disk_dir:
            cache_file = _disk_cache_path(disk_dir, model_name, key)
            if cache_file.is_file():
                memory_cache[key] = np.load(cache_file)
                continue
        if key not in seen_missing:
            seen_missing.add(key)
            missing_keys.append(key)
            missing_texts.append(text)
    if missing_texts:
        encoded = encode_texts(missing_texts, model_name, batch_size)
        for key, vector in zip(missing_keys, encoded, strict=True):
            memory_cache[key] = vector
            if disk_dir:
                np.save(_disk_cache_path(disk_dir, model_name, key), vector)
    return np.stack([memory_cache[key] for key in record_keys])


def semantic_matches(
    left: Iterable[Record],
    right: Iterable[Record],
    model_name: str,
    threshold: float,
    top_k: int,
    stats: MatchingStats | None = None,
    batch_size: int = 64,
    cache: dict[str, np.ndarray] | None = None,
    cache_dir: str | Path | None = None,
    use_key: bool = False,
) -> list[SemanticMatch]:
    left_records = [
        record
        for record in left
        if record.text_eligible and (record.key_text if use_key else record.text)
    ]
    right_records = [
        record
        for record in right
        if record.text_eligible and (record.key_text if use_key else record.text)
    ]
    if not left_records or not right_records:
        return []
    shared_cache = cache if cache is not None else {}
    left_vectors = encode_records(
        left_records,
        model_name,
        batch_size=batch_size,
        cache=shared_cache,
        cache_dir=cache_dir,
        use_key=use_key,
    )
    right_vectors = encode_records(
        right_records,
        model_name,
        batch_size=batch_size,
        cache=shared_cache,
        cache_dir=cache_dir,
        use_key=use_key,
    )
    matches: list[SemanticMatch] = []
    query_batch_size = max(1, batch_size)
    effective_k = min(top_k, len(right_records))
    for start in range(0, len(left_records), query_batch_size):
        end = min(start + query_batch_size, len(left_records))
        scores = left_vectors[start:end] @ right_vectors.T
        for offset, row in enumerate(scores):
            left_index = start + offset
            if effective_k < len(right_records):
                top_unsorted = np.argpartition(row, -effective_k)[-effective_k:]
                candidate_indices = top_unsorted[np.argsort(row[top_unsorted])[::-1]]
            else:
                candidate_indices = np.argsort(row)[::-1]
            for rank, right_index in enumerate(candidate_indices, start=1):
                score = float(row[right_index])
                if score < threshold:
                    continue
                matches.append(
                    SemanticMatch(
                        left=left_records[left_index],
                        right=right_records[int(right_index)],
                        score=score,
                        rank=rank,
                    )
                )
    if stats:
        stats.semantic_candidates += len(matches)
    return matches
