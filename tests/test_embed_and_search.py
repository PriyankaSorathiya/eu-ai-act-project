"""Tests for embedding and search, with a tiny fake model (no download needed). Run: pytest"""
import numpy as np

from src.embed import embed_texts
from src.try_search import search


class FakeModel:
    """Turns text into a vector by counting a few key words. Good enough to test the code."""
    WORDS = ["prohibited", "delete", "löschen", "definition"]

    def encode(self, texts, normalize_embeddings=True, **kwargs):
        rows = []
        for text in texts:
            v = np.array([text.lower().count(w) for w in self.WORDS], dtype=float) + 0.01
            rows.append(v / np.linalg.norm(v) if normalize_embeddings else v)
        return np.array(rows)


CHUNKS = [
    {"citation": "AI Act, Article 5", "text": "These AI practices are prohibited.", "lang": "en"},
    {"citation": "GDPR, Article 17", "text": "The controller shall delete data.", "lang": "en"},
    {"citation": "DSGVO, Artikel 17", "text": "Daten löschen.", "lang": "de"},
]


def test_vectors_have_length_one():
    vectors = embed_texts(FakeModel(), [c["text"] for c in CHUNKS])
    assert vectors.shape == (3, 4)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert vectors.dtype == np.float32


def test_search_finds_the_right_chunk_first():
    model = FakeModel()
    vectors = embed_texts(model, [c["text"] for c in CHUNKS])
    results = search("Which practices are prohibited?", model, vectors, CHUNKS, top_k=2)
    assert results[0][1]["citation"] == "AI Act, Article 5"
    assert results[0][0] >= results[1][0]  # best score first
