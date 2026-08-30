from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .matching import MatchingStats
from .models import Record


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
    return np.asarray(vectors, dtype=np.float32)


def semantic_matches(
    left: Iterable[Record],
    right: Iterable[Record],
    model_name: str,
    threshold: float,
    top_k: int,
    stats: MatchingStats | None = None,
    batch_size: int = 64,
) -> list[SemanticMatch]:
    left_records = [record for record in left if record.text]
    right_records = [record for record in right if record.text]
    if not left_records or not right_records:
        return []
    left_vectors = encode_texts(
        [record.text for record in left_records], model_name, batch_size
    )
    right_vectors = encode_texts(
        [record.text for record in right_records], model_name, batch_size
    )
    matches: list[SemanticMatch] = []
    query_batch_size = max(1, batch_size)
    for start in range(0, len(left_records), query_batch_size):
        end = min(start + query_batch_size, len(left_records))
        scores = left_vectors[start:end] @ right_vectors.T
        for offset, row in enumerate(scores):
            left_index = start + offset
            candidate_indices = np.argsort(row)[::-1][:top_k]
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
