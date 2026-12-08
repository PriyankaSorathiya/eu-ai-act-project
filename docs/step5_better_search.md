# Step 5: Better search (hybrid search + reranker)

## What we did
We made the search smarter in three ways, and built one LlamaIndex retriever to compare.

| Part | What it does |
|---|---|
| **Hybrid search** | Runs two searches: **vector** (same meaning) and **BM25** (same words). Then mixes them. |
| **Exact article lookup** | If the question names an article ("Article 22 GDPR", "Artikel 5 KI-Verordnung"), that article is always included. |
| **Reranker** | A second model reads the question and each of the top 20 chunks *together* and gives a better score. The best 6 go to the LLM. |
| **Filters** | Only one law (`--law GDPR`), only one language (default: the language of the question). |
| **LlamaIndex** | The same hybrid idea built with LlamaIndex's `QueryFusionRetriever`, to compare frameworks. |

## Why
- **Vector search is weak with exact words.** "Article 22" or "Hochrisiko" are exact words. Embeddings
  capture *meaning*, so they can miss them. **BM25** is the classic keyword search (like Google in the 2000s)
  and catches exact words.
- **Mixing two lists fairly:** BM25 scores and cosine scores are on different scales. **Reciprocal Rank Fusion
  (RRF)** only looks at the *rank*: a chunk gets `1/(60 + rank)` from each list. Chunks high in *both* lists win.
- **Why a reranker?** The embedding model turns question and chunk into vectors *separately*. A reranker
  (a "cross-encoder") reads them *together*, so it understands better if the chunk really answers the question.
  It is slower, so it only checks the top 20, not all 2,051 chunks.
- The reranker score (0 to 1) also tells us when **nothing** fits. Step 7 uses this to detect off-topic questions.

## How
```
question ─┬─> vector search (Qdrant, top 20) ─┐
          ├─> BM25 keyword search (top 20) ───┼─> RRF mix ─> + named articles ─> reranker ─> top 6 ─> LLM
          └─> "Article 22"? exact lookup ─────┘
```
- Reranker model: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`: small (118M parameters, ~0.5 GB), multilingual
  (incl. German), fast on a laptop CPU. A stronger but bigger option is `BAAI/bge-reranker-v2-m3` (~2.3 GB):
  set `RERANK_MODEL` in `.env` if your laptop has enough memory.
- Search mode is a setting: `RETRIEVAL_MODE=vector | hybrid | rerank` (or `--mode` in `ask.py`).

## Small fix in this step
Numbers like 10<sup>25</sup> (the AI Act's compute limit for big AI models) were read as "10 25".
The parser now keeps them as `10^25`. `src/embed.py` now only re-embeds chunks whose text changed,
so re-running Steps 1-3 takes minutes, not half an hour.

## Files
| File | What it does |
|---|---|
| `src/hybrid.py` | BM25, RRF, article lookup, reranker, `HybridRetriever` (a LangChain retriever) |
| `src/pipeline.py` | builds the retriever; loads each model only once |
| `src/llamaindex_retriever.py` | the LlamaIndex version |
| `src/compare_search.py` | shows all 4 methods side by side for one question |
| `tests/test_hybrid.py` | tests with small fake data |

The real comparison (with numbers) is in Step 6.
