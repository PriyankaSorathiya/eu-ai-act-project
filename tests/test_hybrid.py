"""Tests for Step 5 (hybrid search, article lookup, reranker), without big models or Docker."""
import numpy as np
from qdrant_client import QdrantClient

from src.embed import embed_texts
from src.hybrid import BM25Index, HybridRetriever, find_references, rerank, rrf_fuse
from src.vector_db import create_collection, upload_chunks
from tests.test_embed_and_search import FakeModel


def chunk(cid, law, lang, kind, number, citation, text):
    return {"chunk_id": cid, "law": law, "lang": lang, "type": kind, "number": number,
            "citation": citation, "title": "", "text": text, "embed_text": f"{citation}\n{text}"}


CHUNKS = [
    chunk("p", "AI Act", "en", "article", "5", "AI Act, Article 5", "These AI practices are prohibited: manipulation."),
    chunk("d", "GDPR", "en", "article", "17", "GDPR, Article 17", "The controller shall delete personal data without delay."),
    chunk("a", "GDPR", "en", "article", "22", "GDPR, Article 22", "Automated individual decision-making, including profiling."),
    chunk("r", "GDPR", "en", "recital", "39", "GDPR, Recital 39", "Data should be kept no longer than necessary."),
    chunk("dde", "GDPR", "de", "article", "17", "DSGVO, Artikel 17", "Recht auf Löschung: Daten löschen."),
]


class FakeReranker:
    """Gives a high score when the chunk shares many words with the question."""

    def scores(self, question, texts):
        q = set(question.lower().split())
        return np.array([len(q & set(t.lower().split())) / 10 for t in texts])


def make_retriever(mode, **kwargs):
    client = QdrantClient(":memory:")
    create_collection(client, size=4, name="eu_law")
    upload_chunks(client, CHUNKS, embed_texts(FakeModel(), [c["embed_text"] for c in CHUNKS]), name="eu_law")
    return HybridRetriever(client=client, embed_model=FakeModel(), bm25=BM25Index(CHUNKS),
                           reranker=FakeReranker() if mode == "rerank" else None, mode=mode, **kwargs)


def ids(results):
    return [c["chunk_id"] for _, c in results]


def test_bm25_finds_exact_words_and_respects_filters():
    index = BM25Index(CHUNKS)
    assert ids(index.search("automated decision profiling", top_k=1)) == ["a"]
    assert ids(index.search("löschen", lang="de")) == ["dde"]
    assert index.search("löschen", lang="en") == []


def test_rrf_prefers_chunks_found_by_both_searches():
    a, b, c = CHUNKS[0], CHUNKS[1], CHUNKS[2]
    fused = rrf_fuse([(0.9, a), (0.8, b)], [(5.0, b), (4.0, c)])
    assert ids(fused)[0] == "d"  # b is in both lists
    assert set(ids(fused)) == {"p", "d", "a"}


def test_find_references_in_english_and_german():
    assert find_references("What does Article 22 GDPR say?") == [("GDPR", "article", "22")]
    assert find_references("Was regelt Artikel 5 der KI-Verordnung?") == [("AI Act", "article", "5")]
    assert find_references("Explain Annex III of the AI Act") == [("AI Act", "annex", "III")]
    assert find_references("artificial intelligence and state of the art") == []


def test_named_article_is_always_included():
    retriever = make_retriever("hybrid", top_k=2, lang="en")
    results = retriever.retrieve_scored("What does Article 22 GDPR say about my rights?")
    assert ids(results)[0] == "a"


def test_rerank_orders_by_reranker_score():
    results = rerank(FakeReranker(), "delete personal data", CHUNKS[:3], top_k=2)
    assert ids(results)[0] == "d"
    assert results[0][0] >= results[1][0]


def test_all_three_modes_return_documents_with_scores():
    for mode in ("vector", "hybrid", "rerank"):
        docs = make_retriever(mode, top_k=3, lang="en").invoke("Which practices are prohibited?")
        assert 1 <= len(docs) <= 3
        assert all("score" in d.metadata and d.metadata["mode"] == mode for d in docs)
        assert all(d.metadata["lang"] == "en" for d in docs)
