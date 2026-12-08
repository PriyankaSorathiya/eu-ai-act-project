"""Step 5 (extra): the same idea built with LlamaIndex, to compare with our own code.

LlamaIndex is another popular RAG framework (like LangChain). Here we use its
QueryFusionRetriever: it runs a vector retriever and a BM25 retriever and mixes
the results with Reciprocal Rank Fusion, like our hybrid search, but without
the exact article lookup and without the reranker.

We reuse our bge-m3 vectors from Step 2, so nothing is embedded twice.
"""
from typing import Any

import numpy as np
from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms.mock import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from src.embed import embed_texts

STEMMER_LANGUAGE = {"en": "english", "de": "german"}


class Bgem3Embedding(BaseEmbedding):
    """Lets LlamaIndex use our sentence-transformers model for questions."""

    model: Any = None

    def _get_query_embedding(self, query: str) -> list[float]:
        return embed_texts(self.model, [query])[0].tolist()

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._get_query_embedding(text)


class LlamaIndexFusion:
    def __init__(self, chunks: list[dict], vectors: np.ndarray, embed_model, top_k: int = 6, candidates: int = 20):
        self.top_k, self.candidates = top_k, candidates
        self.embedding = Bgem3Embedding(model=embed_model)
        self.chunks = {c["chunk_id"]: c for c in chunks}
        self.nodes = [
            TextNode(id_=c["chunk_id"], text=c["embed_text"], embedding=v.tolist(),
                     metadata={"law": c["law"], "lang": c["lang"]})
            for c, v in zip(chunks, vectors)
        ]
        self._retrievers = {}

    def _retriever(self, lang: str, law: str | None):
        # one retriever per language (+ law): BM25 needs the right word stemmer for German/English
        key = (lang, law)
        if key not in self._retrievers:
            nodes = [n for n in self.nodes
                     if n.metadata["lang"] == lang and (law is None or n.metadata["law"] == law)]
            index = VectorStoreIndex(nodes, embed_model=self.embedding)
            vector = index.as_retriever(similarity_top_k=self.candidates)
            bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=self.candidates,
                                               language=STEMMER_LANGUAGE[lang])
            self._retrievers[key] = QueryFusionRetriever(
                [vector, bm25], llm=MockLLM(), mode="reciprocal_rerank",
                similarity_top_k=self.top_k, num_queries=1, use_async=False,
            )
        return self._retrievers[key]

    def retrieve_scored(self, question: str, lang: str = "en", law: str | None = None) -> list[tuple[float, dict]]:
        results = self._retriever(lang, law).retrieve(question)
        return [(r.score or 0.0, self.chunks[r.node.node_id]) for r in results][: self.top_k]
