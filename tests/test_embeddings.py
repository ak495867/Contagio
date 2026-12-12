import numpy as np

from contagio import embeddings
from contagio.embeddings import semantic_matches
from contagio.models import Record
from contagio.normalize import fingerprint_text, normalize_text


def record(source: str, index: int, text: str) -> Record:
    normalized = normalize_text(text)
    return Record(
        source=source,
        index=index,
        values={"text": text},
        text=normalized,
        fingerprint=fingerprint_text(normalized),
        source_digest=f"digest-{source}",
        row_key=f"row-{index}",
    )


def test_semantic_matches_uses_normalized_vector_scores(monkeypatch) -> None:
    class FakeModel:
        def encode(self, texts, **kwargs):
            return np.asarray(
                [[1.0, 0.0] if "cat" in text else [0.0, 1.0] for text in texts]
            )

    monkeypatch.setattr(embeddings, "_load_model", lambda model_name: FakeModel())
    matches = semantic_matches(
        [record("left", 0, "a cat")],
        [record("right", 1, "a feline"), record("right", 2, "a cat")],
        model_name="fake",
        threshold=0.9,
        top_k=1,
    )
    assert len(matches) == 1
    assert matches[0].right.index == 2
    assert matches[0].score == 1.0


def test_semantic_matches_normalizes_vectors_and_reuses_cache(monkeypatch, tmp_path) -> None:
    encode_calls: list[list[str]] = []

    class UnnormalizedModel:
        def encode(self, texts, **kwargs):
            encode_calls.append(list(texts))
            return np.asarray(
                [[3.0, 4.0] if "cat" in text else [0.0, 5.0] for text in texts]
            )

    monkeypatch.setattr(embeddings, "_load_model", lambda model_name: UnnormalizedModel())
    cache: dict[str, np.ndarray] = {}
    left = [record("left", 0, "a cat")]
    right = [
        record("right", 0, "a dog"),
        record("right", 1, "another cat"),
        record("right", 2, "a cat"),
    ]
    first = semantic_matches(
        left,
        right,
        model_name="fake-norm",
        threshold=0.95,
        top_k=2,
        cache=cache,
        cache_dir=tmp_path,
    )
    assert len(first) == 2
    assert first[0].score == 1.0
    assert len(encode_calls) == 2

    second = semantic_matches(
        left,
        right,
        model_name="fake-norm",
        threshold=0.95,
        top_k=2,
        cache={},
        cache_dir=tmp_path,
    )
    assert len(second) == 2
    assert len(encode_calls) == 2


def test_scan_runs_semantic_leakage_and_benchmark_with_shared_cache(
    monkeypatch, tmp_path
) -> None:
    from contagio.scanner import ScanOptions, scan

    calls: list[list[str]] = []

    class FakeModel:
        def encode(self, texts, **kwargs):
            calls.append(list(texts))
            return np.asarray(
                [[1.0, 0.0] if ("planet" in t or "world" in t) else [0.0, 1.0] for t in texts]
            )

    monkeypatch.setattr(embeddings, "_load_model", lambda model_name: FakeModel())
    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    ref = tmp_path / "ref.jsonl"
    train.write_text('{"text": "hello planet earth"}\n', encoding="utf-8")
    test.write_text('{"text": "hello world globe"}\n', encoding="utf-8")
    ref.write_text('{"text": "hello world sphere"}\n', encoding="utf-8")
    report = scan(
        [str(train), str(test)],
        [str(ref)],
        options=ScanOptions(
            semantic_model="fake-mini",
            semantic_threshold=0.9,
            benchmark_splits=["test"],
        ),
    )
    assert report.metrics["finding_counts"]["semantic_leakage"] == 1
    assert report.metrics["finding_counts"]["semantic_benchmark_contamination"] == 1
    assert len(calls) == 3
