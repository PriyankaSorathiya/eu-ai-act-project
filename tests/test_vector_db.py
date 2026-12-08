"""Tests for Qdrant, using Qdrant's in-memory mode (no Docker needed). Run: pytest"""
import numpy as np
from qdrant_client import QdrantClient

from src.vector_db import create_collection, point_id, search, upload_chunks

CHUNKS = [
    {"chunk_id": "a-en", "law": "AI Act", "lang": "en", "type": "article", "citation": "AI Act, Article 5", "text": "prohibited", "embed_text": "x"},
    {"chunk_id": "a-de", "law": "AI Act", "lang": "de", "type": "article", "citation": "KI-Verordnung, Artikel 5", "text": "verboten", "embed_text": "x"},
    {"chunk_id": "g-en", "law": "GDPR", "lang": "en", "type": "article", "citation": "GDPR, Article 17", "text": "erasure", "embed_text": "x"},
    {"chunk_id": "g-rec", "law": "GDPR", "lang": "en", "type": "recital", "citation": "GDPR, Recital 65", "text": "erasure recital", "embed_text": "x"},
]
# 3-number vectors: first number = "prohibited" meaning, second = "erasure" meaning
VECTORS = np.array([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0.1, 0.9, 0]], dtype=np.float32)


def make_db():
    client = QdrantClient(":memory:")
    create_collection(client, size=3, name="test")
    upload_chunks(client, CHUNKS, VECTORS, name="test")
    return client


def test_upload_stores_all_chunks_without_embed_text():
    client = make_db()
    assert client.count("test", exact=True).count == 4
    _, payload = search(client, np.array([1, 0, 0]), top_k=1, name="test")[0]
    assert "embed_text" not in payload  # we don't need to store it twice


def test_search_returns_most_similar_first():
    results = search(make_db(), np.array([1, 0, 0]), top_k=2, name="test")
    assert [p["citation"] for _, p in results] == ["AI Act, Article 5", "KI-Verordnung, Artikel 5"]
    assert results[0][0] >= results[1][0]


def test_filters_by_law_language_and_type():
    db = make_db()
    query = np.array([0.5, 0.5, 0])
    assert {p["lang"] for _, p in search(db, query, top_k=4, lang="de", name="test")} == {"de"}
    assert {p["law"] for _, p in search(db, query, top_k=4, law="GDPR", name="test")} == {"GDPR"}
    only_recitals = search(db, query, top_k=4, law="GDPR", kind="recital", name="test")
    assert [p["citation"] for _, p in only_recitals] == ["GDPR, Recital 65"]


def test_point_id_is_stable():
    assert point_id("gdpr-en-article-17-1") == point_id("gdpr-en-article-17-1")
    assert point_id("gdpr-en-article-17-1") != point_id("gdpr-en-article-17-2")


def test_running_twice_replaces_old_data():
    client = make_db()
    create_collection(client, size=3, name="test")
    upload_chunks(client, CHUNKS[:2], VECTORS[:2], name="test")
    assert client.count("test", exact=True).count == 2
