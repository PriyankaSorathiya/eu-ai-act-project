"""Step 2c: a first test of search, before we have a database.

Run:  python -m src.try_search "What is a high-risk AI system?"
or    python -m src.try_search            (runs 3 example questions)

It turns your question into a vector and finds the chunks with the most
similar vectors. Similarity = dot product, because all vectors have length 1.
In Step 3, Qdrant will do this job for us, much faster.
"""
import json
import sys

import numpy as np

from src.embed import INFO_FILE, VECTORS_FILE, embed_texts, load_chunks, load_model

EXAMPLES = [
    "Which AI practices are prohibited?",
    "Wann muss ein Unternehmen personenbezogene Daten löschen?",  # German question
    "What is an AI system?",
]


def search(question: str, model, vectors: np.ndarray, chunks: list[dict], top_k: int = 5) -> list[tuple[float, dict]]:
    query = embed_texts(model, [question])[0]
    scores = vectors @ query  # one similarity score per chunk
    best = np.argsort(-scores)[:top_k]
    return [(float(scores[i]), chunks[i]) for i in best]


def main():
    chunks = load_chunks()
    vectors = np.load(VECTORS_FILE)
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    if info["chunk_ids"] != [c["chunk_id"] for c in chunks]:
        sys.exit("The chunks changed after embedding. Run: python -m src.embed")

    model = load_model()
    questions = sys.argv[1:] or EXAMPLES
    for question in questions:
        print(f"\nQuestion: {question}")
        for score, chunk in search(question, model, vectors, chunks):
            preview = chunk["text"][:110].replace("\n", " ")
            print(f"  {score:.2f}  [{chunk['lang']}] {chunk['citation']}: {preview}...")


if __name__ == "__main__":
    main()
