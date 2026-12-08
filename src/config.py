"""Loads settings from the .env file so every script uses the same values.

Every setting has a default, so the project also works without a .env file.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "eval"

# Step 2: embeddings
EMBED_MODEL = (os.getenv("EMBED_MODEL") or "BAAI/bge-m3")

# Step 3: vector database (QDRANT_API_KEY is only needed for Qdrant Cloud, Step 11)
QDRANT_URL = (os.getenv("QDRANT_URL") or "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_COLLECTION = (os.getenv("QDRANT_COLLECTION") or "eu_law")

# Step 4 + 9: the LLM. LLM_PROVIDER is "ollama" (free, on your laptop), "azure" (Azure OpenAI)
# or "openai_compatible" (any OpenAI-style API, e.g. Groq's free tier - a backup if Azure OpenAI is blocked)
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or "ollama")
OLLAMA_MODEL = (os.getenv("OLLAMA_MODEL") or "qwen3:4b-instruct-2507-q4_K_M")
OLLAMA_URL = (os.getenv("OLLAMA_URL") or "http://localhost:11434")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX") or "4096")  # the LLM's "working memory" in tokens
AZURE_OPENAI_ENDPOINT = (os.getenv("AZURE_OPENAI_ENDPOINT") or "")
AZURE_OPENAI_API_KEY = (os.getenv("AZURE_OPENAI_API_KEY") or "")
AZURE_OPENAI_DEPLOYMENT = (os.getenv("AZURE_OPENAI_DEPLOYMENT") or "")
AZURE_OPENAI_API_VERSION = (os.getenv("AZURE_OPENAI_API_VERSION") or "2024-10-21")
OPENAI_BASE_URL = (os.getenv("OPENAI_BASE_URL") or "https://api.groq.com/openai/v1")
OPENAI_API_KEY = (os.getenv("OPENAI_API_KEY") or "")
OPENAI_MODEL = (os.getenv("OPENAI_MODEL") or "")
# Prices in US dollars per 1 million tokens (check the Azure price page; 0 for Ollama)
PRICE_INPUT_PER_M = float((os.getenv("PRICE_INPUT_PER_M") or "0"))
PRICE_OUTPUT_PER_M = float((os.getenv("PRICE_OUTPUT_PER_M") or "0"))

# Step 5: better search. RETRIEVAL_MODE is "vector", "hybrid" or "rerank" (hybrid + reranker)
RETRIEVAL_MODE = (os.getenv("RETRIEVAL_MODE") or "rerank")
# Small multilingual reranker (~0.5 GB, fast on a laptop CPU). Stronger but ~2.3 GB: BAAI/bge-reranker-v2-m3
RERANK_MODEL = (os.getenv("RERANK_MODEL") or "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

# How many chunks go to the LLM (fewer = faster, less noise). Chunks with a reranker score
# below MIN_SOURCE_SCORE are left out (the best chunk is always kept).
TOP_K = int(os.getenv("TOP_K") or "4")
MIN_SOURCE_SCORE = float(os.getenv("MIN_SOURCE_SCORE") or "0.2")

# Step 7: guardrails. Below this reranker score, a question counts as "not about these laws"
MIN_RELEVANCE = float((os.getenv("MIN_RELEVANCE") or "0.05"))

# Step 9: monitoring and cache
LANGFUSE_PUBLIC_KEY = (os.getenv("LANGFUSE_PUBLIC_KEY") or "")
LANGFUSE_SECRET_KEY = (os.getenv("LANGFUSE_SECRET_KEY") or "")
LANGFUSE_HOST = (os.getenv("LANGFUSE_HOST") or "https://cloud.langfuse.com")
CACHE_FILE = Path(os.getenv("CACHE_FILE", str(ROOT / "data" / "cache.sqlite")))
CACHE_ENABLED = (os.getenv("CACHE_ENABLED") or "true").lower() == "true"
