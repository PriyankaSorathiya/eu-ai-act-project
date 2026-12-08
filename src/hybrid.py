"""Step 5: better search = hybrid search + reranker + exact article lookup.

Three ideas, used together:

1. Hybrid search: two searches, then mix the results.
   - Vector search (Step 3) finds chunks with the same MEANING.
   - BM25 keyword search finds chunks with the same WORDS (good for "Article 22",
     "Hochrisiko", "data protection officer").
   - Reciprocal Rank Fusion (RRF) mixes the two ranked lists into one.

2. Exact article lookup: if the question names an article ("Article 22 GDPR",
   "Artikel 5 KI-Verordnung"), that article is always added to the candidates.

3. Reranker: a second, more careful model reads the question and each candidate
   chunk TOGETHER and gives a better score. It is slower, so it only checks the
   top ~20 candidates, not all 2,051 chunks.
"""
import re
from typing import Any

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.embed import embed_texts
from src.vector_db import search as vector_search

TOKEN = re.compile(r"\w+", re.UNICODE)
RRF_K = 60  # standard value for Reciprocal Rank Fusion


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


# ---------- 1. BM25 keyword search ----------
class BM25Index:
    """Keyword search over all chunks (kept in memory; 2,051 chunks is small)."""

    def __init__(self, chunks: list[dict]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])
        self.fields = {f: np.array([c.get(f) for c in chunks]) for f in ("law", "lang", "type")}

    def search(self, question: str, top_k: int = 20, law=None, lang=None, kind=None) -> list[tuple[float, dict]]:
        scores = self.bm25.get_scores(tokenize(question))
        mask = np.ones(len(self.chunks), dtype=bool)
        for field, value in (("law", law), ("lang", lang), ("type", kind)):
            if value:
                mask &= self.fields[field] == value
        scores = np.where(mask, scores, -np.inf)
        best = np.argsort(-scores)[:top_k]
        return [(float(scores[i]), self.chunks[i]) for i in best if scores[i] > 0]


# ---------- 2. Mix two ranked lists ----------
def rrf_fuse(*ranked_lists: list[tuple[float, dict]], k: int = RRF_K) -> list[tuple[float, dict]]:
    """Reciprocal Rank Fusion: a chunk gets 1/(k + rank) from every list it is in.
    Chunks that rank high in BOTH lists win. Only the rank counts, not the raw score,
    so we can mix BM25 scores and cosine scores fairly."""
    totals, chunks = {}, {}
    for ranked in ranked_lists:
        for rank, (_, chunk) in enumerate(ranked, start=1):
            cid = chunk["chunk_id"]
            totals[cid] = totals.get(cid, 0.0) + 1.0 / (k + rank)
            chunks[cid] = chunk
    order = sorted(totals, key=totals.get, reverse=True)
    return [(totals[cid], chunks[cid]) for cid in order]


# ---------- 3. Exact article lookup ----------
REFERENCE = re.compile(
    r"\b(?P<kind>article|art\.?|artikel|recital|erwägungsgrund|annex|anhang)\s*(?P<number>\d+[a-z]?|[ivxlc]+)\b",
    re.I,
)
KIND_WORDS = {"article": "article", "art": "article", "art.": "article", "artikel": "article",
              "recital": "recital", "erwägungsgrund": "recital", "annex": "annex", "anhang": "annex"}
LAW_WORDS = {
    "GDPR": re.compile(r"\b(gdpr|dsgvo|ds-gvo|data protection regulation|datenschutz-grundverordnung)\b", re.I),
    "AI Act": re.compile(r"\b(ai act|ai-act|ki-verordnung|ki-vo|artificial intelligence act)\b", re.I),
}


def find_references(question: str, law: str | None = None) -> list[tuple[str | None, str, str]]:
    """'What does Article 22 GDPR say?' -> [('GDPR', 'article', '22')]."""
    if law is None:
        named = [name for name, pattern in LAW_WORDS.items() if pattern.search(question)]
        law = named[0] if len(named) == 1 else None
    refs = []
    for m in REFERENCE.finditer(question):
        kind = KIND_WORDS[m.group("kind").lower()]
        number = m.group("number")
        number = number.upper() if kind == "annex" else number.lower()
        if kind == "annex" and not re.fullmatch(r"[IVXLC]+", number):
            continue
        refs.append((law, kind, number))
    return refs


def lookup_chunks(index: BM25Index, refs, lang: str | None, limit: int = 4) -> list[dict]:
    found = []
    for law, kind, number in refs:
        hits = [c for c in index.chunks
                if c["type"] == kind and c["number"] == number
                and (law is None or c["law"] == law) and (lang is None or c["lang"] == lang)]
        found += hits[:limit]
    return found


# ---------- 4. Reranker ----------
class Reranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=512)

    def scores(self, question: str, texts: list[str]) -> np.ndarray:
        raw = np.asarray(self.model.predict([(question, t) for t in texts], batch_size=8), dtype=float)
        # Some models give raw numbers ("logits"); turn them into 0..1 so 0.5 means "maybe relevant"
        if raw.min() < 0 or raw.max() > 1:
            raw = 1 / (1 + np.exp(-raw))
        return raw


def rerank_text(chunk: dict) -> str:
    return chunk.get("embed_text") or f"{chunk['citation']} – {chunk.get('title', '')}\n{chunk['text']}"


def rerank(reranker, question: str, candidates: list[dict], top_k: int) -> list[tuple[float, dict]]:
    scores = reranker.scores(question, [rerank_text(c) for c in candidates])
    order = np.argsort(-scores)[:top_k]
    return [(float(scores[i]), candidates[i]) for i in order]


# ---------- Put it together as a LangChain retriever ----------
class HybridRetriever(BaseRetriever):
    """mode = "vector" (Step 4), "hybrid" (BM25 + vector) or "rerank" (hybrid + reranker)."""

    client: Any = None
    embed_model: Any = None
    bm25: Any = None
    reranker: Any = None
    mode: str = "rerank"
    top_k: int = 6
    candidates: int = 20
    law: str | None = None
    lang: str | None = None
    kind: str | None = None

    def retrieve_scored(self, question: str) -> list[tuple[float, dict]]:
        filters = {"law": self.law, "lang": self.lang, "kind": self.kind}
        vector = embed_texts(self.embed_model, [question])[0]
        vector_hits = vector_search(self.client, vector, top_k=self.candidates, **filters)
        if self.bm25 is not None:  # use the full chunk (with embed_text) from our local copy
            vector_hits = [(s, self.bm25.by_id.get(p["chunk_id"], p)) for s, p in vector_hits]
        if self.mode == "vector":
            return vector_hits[: self.top_k]

        keyword_hits = self.bm25.search(question, top_k=self.candidates, **filters)
        fused = rrf_fuse(vector_hits, keyword_hits)

        # exact article lookup: put named articles first
        exact = lookup_chunks(self.bm25, find_references(question, self.law), self.lang)
        exact_ids = {c["chunk_id"] for c in exact}
        fused = [(1.0, c) for c in exact] + [(s, c) for s, c in fused if c["chunk_id"] not in exact_ids]

        if self.mode == "hybrid" or self.reranker is None:
            return fused[: self.top_k]
        pool = [c for _, c in fused[: max(self.candidates, len(exact))]]
        return rerank(self.reranker, question, pool, self.top_k)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [
            Document(page_content=chunk["text"], metadata={**chunk, "score": score, "mode": self.mode})
            for score, chunk in self.retrieve_scored(query)
        ]
