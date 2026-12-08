"""One place that builds everything the app needs, so ask.py, the API and the
evaluation all use exactly the same setup.

The big models are loaded only once (lru_cache), because loading takes seconds.
"""
from functools import lru_cache

from src.config import RERANK_MODEL, RETRIEVAL_MODE, TOP_K
from src.embed import load_chunks, load_model
from src.hybrid import BM25Index, HybridRetriever, Reranker
from src.vector_db import get_client


@lru_cache
def embed_model():
    return load_model()


@lru_cache
def bm25_index():
    return BM25Index(load_chunks())


@lru_cache
def reranker():
    return Reranker(RERANK_MODEL)


@lru_cache
def qdrant():
    return get_client()


def build_retriever(mode: str = RETRIEVAL_MODE, law=None, lang=None, kind=None, top_k: int = TOP_K) -> HybridRetriever:
    if mode not in ("vector", "hybrid", "rerank"):
        raise ValueError(f"Unknown mode {mode!r}: use vector, hybrid or rerank")
    return HybridRetriever(
        client=qdrant(),
        embed_model=embed_model(),
        bm25=bm25_index(),
        reranker=reranker() if mode == "rerank" else None,
        mode=mode,
        top_k=top_k,
        law=law,
        lang=lang,
        kind=kind,
    )
