"""Step 10: a small, fast evaluation for GitHub Actions (runs on every push).

The cloud test computer has no GPU and no Ollama, and downloading bge-m3 every time
would be slow. So this check uses only the parts that need no big model:
keyword search (BM25) + exact article lookup, on the 47 answerable test questions.

If a code change breaks parsing, chunking or search, hit@6 drops and the check fails.

Run:  python -m src.ci_eval
"""
import sys

from src.chunking import chunk_record
from src.config import PROCESSED_DIR
from src.evaluate import load_questions, retrieval_scores
from src.hybrid import BM25Index, find_references, lookup_chunks

MIN_HIT_AT_6 = 0.80  # measured 0.87 on 2026-11-20; fail if search gets clearly worse


def main() -> int:
    import json

    records = [json.loads(line) for line in (PROCESSED_DIR / "laws.jsonl").open(encoding="utf-8")]
    chunks = [c for r in records for c in chunk_record(r)]
    index = BM25Index(chunks)
    questions = [q for q in load_questions() if q["expected"]]

    results = []
    for q in questions:
        exact = lookup_chunks(index, find_references(q["question"]), q["lang"])
        seen = {c["chunk_id"] for c in exact}
        hits = [c for _, c in index.search(q["question"], top_k=6, lang=q["lang"]) if c["chunk_id"] not in seen]
        results.append((exact + hits)[:6])

    s = retrieval_scores(results, [q["expected"] for q in questions])
    print(f"{len(chunks)} chunks, {s['questions']} questions: hit@1 {s['hit@1']:.0%}  hit@3 {s['hit@3']:.0%}  "
          f"hit@6 {s['hit@6']:.0%}  MRR {s['mrr']:.2f}")
    if s["hit@6"] < MIN_HIT_AT_6:
        print(f"FAILED: hit@6 is below {MIN_HIT_AT_6:.0%}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
