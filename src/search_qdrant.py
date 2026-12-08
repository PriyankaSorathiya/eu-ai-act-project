"""Step 3b: search with Qdrant, with optional filters.

Examples:
  python -m src.search_qdrant "Which AI practices are prohibited?"
  python -m src.search_qdrant "Recht auf Löschung" --lang de
  python -m src.search_qdrant "fines" --law GDPR --type article
"""
import argparse

from src.embed import embed_texts, load_model
from src.vector_db import get_client, search


def main():
    parser = argparse.ArgumentParser(description="Search the EU AI Act and GDPR")
    parser.add_argument("question")
    parser.add_argument("--law", choices=["AI Act", "GDPR"], help="only this law")
    parser.add_argument("--lang", choices=["en", "de"], help="only this language")
    parser.add_argument("--type", dest="kind", choices=["article", "recital", "annex"], help="only this type")
    parser.add_argument("--top", type=int, default=5, help="how many results")
    args = parser.parse_args()

    model = load_model()
    query_vector = embed_texts(model, [args.question])[0]
    results = search(get_client(), query_vector, top_k=args.top, law=args.law, lang=args.lang, kind=args.kind)

    print(f"\nQuestion: {args.question}")
    for score, chunk in results:
        preview = chunk["text"][:110].replace("\n", " ")
        print(f"  {score:.2f}  [{chunk['lang']}] {chunk['citation']}: {preview}...")


if __name__ == "__main__":
    main()
