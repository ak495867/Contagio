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
