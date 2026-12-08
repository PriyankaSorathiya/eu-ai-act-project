"""Step 5: compare the search methods side by side for one question.

Run:  python -m src.compare_search "What does Article 22 GDPR say?"

Shows the top 5 chunks from:
  vector     - Step 4: meaning only
  hybrid     - Step 5: meaning + keywords + exact article lookup
  rerank     - Step 5: hybrid + reranker (the default for the app)
  llamaindex - the same idea built with LlamaIndex (vector + BM25, no reranker)
"""
import argparse

import numpy as np

from src.embed import VECTORS_FILE, load_chunks
from src.llamaindex_retriever import LlamaIndexFusion
from src.pipeline import build_retriever, embed_model
from src.rag import detect_language


def show(name: str, results: list[tuple[float, dict]]):
    print(f"\n--- {name} ---")
    for i, (score, chunk) in enumerate(results, start=1):
        print(f" {i}. {score:6.3f}  {chunk['citation']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--law", choices=["AI Act", "GDPR"])
    args = parser.parse_args()
    lang = detect_language(args.question)
    print(f"Question: {args.question}   (language: {lang})")

    for mode in ("vector", "hybrid", "rerank"):
        retriever = build_retriever(mode, law=args.law, lang=lang, top_k=5)
        show(mode, retriever.retrieve_scored(args.question))

    fusion = LlamaIndexFusion(load_chunks(), np.load(VECTORS_FILE), embed_model(), top_k=5)
    show("llamaindex", fusion.retrieve_scored(args.question, lang=lang, law=args.law))


if __name__ == "__main__":
    main()
