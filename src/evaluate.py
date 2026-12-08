"""Step 6: evaluation = measure how good the assistant is, with ~50 test questions.

Three parts (run them one by one):

  python -m src.evaluate retrieval            # 6a: does search find the right article?   (~5 min)
  python -m src.evaluate answers --limit 10   # 6b: are the answers correct and grounded?  (slow, LLM)
  python -m src.evaluate report               # 6c: write the comparison table (eval/results.md)

The test questions are in eval/questions.jsonl. Each has the article(s) that contain
the answer ("expected") and a short correct answer ("reference").

Retrieval metrics (no LLM needed, objective):
  hit@1, hit@3, hit@6 = in how many questions an expected article is in the top 1 / 3 / 6 chunks
  MRR = mean reciprocal rank: 1 if the first chunk is right, 1/2 if the second, ... (higher = better)

Answer metrics:
  correct (1-5)   LLM-as-judge: how well the answer matches the reference answer
  grounded (%)    LLM-as-judge: is every statement supported by the sources?
  cites right (%) the answer cites at least one expected article
  off-topic OK    for the 4 off-topic questions: the assistant refused instead of answering
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from src.config import EVAL_DIR

QUESTIONS_FILE = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
SYSTEMS = {
    "vector": "Step 4: vector search",
    "hybrid": "Step 5: hybrid (BM25 + vector + article lookup)",
    "rerank": "Step 5: hybrid + reranker",
    "llamaindex": "LlamaIndex fusion (vector + BM25)",
}
ANSWER_SYSTEMS = ["vector", "rerank"]  # Step 4 vs Step 5, as in the plan


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def article_key(item: dict) -> tuple:
    return (item["law"], item["type"], item["number"])


# ---------- 6a. Retrieval ----------
def retrieval_scores(results: list[list[dict]], expected: list[list[dict]]) -> dict:
    """results[i] = retrieved chunks for question i; expected[i] = expected articles."""
    ranks = []
    for chunks, exp in zip(results, expected):
        wanted = {article_key(e) for e in exp}
        rank = next((i for i, c in enumerate(chunks, start=1) if article_key(c) in wanted), None)
        ranks.append(rank)
    n = len(ranks)
    return {
        "questions": n,
        "hit@1": sum(r is not None and r <= 1 for r in ranks) / n,
        "hit@3": sum(r is not None and r <= 3 for r in ranks) / n,
        "hit@6": sum(r is not None and r <= 6 for r in ranks) / n,
        "mrr": float(np.mean([1 / r if r else 0 for r in ranks])),
        "ranks": ranks,
    }


def run_retrieval(systems: list[str]) -> dict:
    from src.embed import VECTORS_FILE, load_chunks
    from src.pipeline import build_retriever, embed_model

    questions = [q for q in load_questions() if q["expected"]]
    report = {}
    fusion = None
    for system in systems:
        start = time.time()
        results = []
        for q in questions:
            if system == "llamaindex":
                if fusion is None:
                    from src.llamaindex_retriever import LlamaIndexFusion
                    fusion = LlamaIndexFusion(load_chunks(), np.load(VECTORS_FILE), embed_model())
                hits = fusion.retrieve_scored(q["question"], lang=q["lang"])
            else:
                hits = build_retriever(system, lang=q["lang"]).retrieve_scored(q["question"])
            results.append([c for _, c in hits])
        scores = retrieval_scores(results, [q["expected"] for q in questions])
        scores["seconds_per_question"] = round((time.time() - start) / len(questions), 2)
        scores["misses"] = [q["id"] for q, r in zip(questions, scores.pop("ranks")) if r is None]
        if system == "rerank":
            scores["threshold"] = suggest_threshold(build_retriever, questions)
        report[system] = scores
        print(f"{system:11} hit@1 {scores['hit@1']:.0%}  hit@3 {scores['hit@3']:.0%}  hit@6 {scores['hit@6']:.0%}  "
              f"MRR {scores['mrr']:.2f}  ({scores['seconds_per_question']} s/question)  missed: {scores['misses']}")
    return report


def suggest_threshold(build_retriever, answerable: list[dict]) -> dict:
    """Step 7 check: the best reranker score for real questions vs. off-topic questions.
    MIN_RELEVANCE in .env should be between the two (off-topic below it, real questions above)."""
    off_topic = [q for q in load_questions() if not q["expected"]]

    def top_score(q):
        hits = build_retriever("rerank", lang=q["lang"]).retrieve_scored(q["question"])
        return hits[0][0] if hits else 0.0

    real = sorted(top_score(q) for q in answerable)
    off = [top_score(q) for q in off_topic]
    result = {"lowest_real_question": round(real[0], 4), "5th_lowest_real_question": round(real[min(4, len(real) - 1)], 4),
              "highest_off_topic": round(max(off), 4) if off else None}
    print(f"   reranker top score: lowest real question {result['lowest_real_question']}, "
          f"5th lowest {result['5th_lowest_real_question']}, highest off-topic {result['highest_off_topic']}  "
          f"-> MIN_RELEVANCE should be between the off-topic and the real scores")
    return result


# ---------- 6b. Answers + LLM-as-judge ----------
JUDGE_PROMPT = """You are a strict examiner for answers about EU law.

QUESTION: {question}

REFERENCE ANSWER (correct): {reference}

SOURCES the assistant was given:
{sources}

ASSISTANT'S ANSWER: {answer}

Grade the ASSISTANT'S ANSWER:
- "correct": 1 to 5. 5 = matches the reference in meaning (wording can differ, a shorter answer is fine
  if what it says is right), 3 = partly right or missing important points, 1 = wrong or no answer.
- "grounded": true if every statement in the answer is supported by the SOURCES, else false.
Reply with JSON only, like: {{"correct": 4, "grounded": true, "reason": "one short sentence"}}"""


def parse_judge(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    correct = data.get("correct")
    return {
        "correct": int(correct) if isinstance(correct, (int, float)) and 1 <= correct <= 5 else None,
        "grounded": data.get("grounded") if isinstance(data.get("grounded"), bool) else None,
        "reason": str(data.get("reason", ""))[:300],
    }


def judge(llm, question: dict, answer: str, sources: list[dict]) -> dict:
    sources_text = "\n\n".join(f"[{s['number']}] {s['citation']}\n{s['text']}" for s in sources) or "(none)"
    prompt = JUDGE_PROMPT.format(question=question["question"], reference=question["reference"],
                                 sources=sources_text, answer=answer)
    return parse_judge(llm.invoke(prompt).content)


def score_answer(question: dict, result: dict) -> dict:
    """The parts we can check without an LLM."""
    if not question["expected"]:  # off-topic question: refusing is right
        return {"off_topic_ok": result["status"] in ("off_topic", "dont_know", "blocked")}
    wanted = {article_key(e) for e in question["expected"]}
    cited = [(s["law"], s["type"], s["article"]) for s in result["sources"] if s["cited"]]
    return {"cites_right": any(c in wanted for c in cited)}


def answers_file(system: str) -> Path:
    return RESULTS_DIR / f"answers_{system}.jsonl"


def run_answers(systems: list[str], limit: int | None, judge_provider: str | None):
    from src.assistant import Assistant
    from src.llm import get_llm

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    questions = load_questions()[:limit] if limit else load_questions()
    judge_llm = get_llm(judge_provider)
    for system in systems:
        path = answers_file(system)
        done = {json.loads(line)["id"] for line in path.open(encoding="utf-8")} if path.exists() else set()
        todo = [q for q in questions if q["id"] not in done]
        print(f"\n{system}: {len(done)} already done, {len(todo)} to do")
        assistant = Assistant(mode=system, use_cache=False)
        for i, q in enumerate(todo, start=1):
            result = assistant.ask(q["question"])
            row = {"id": q["id"], "lang": q["lang"], "status": result["status"], "answer": result["answer"],
                   "seconds": result["seconds"], "sources": result["sources"],
                   "input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"],
                   **score_answer(q, result)}
            if q["expected"] and result["status"] in ("answered", "no_citation", "dont_know"):
                row.update(judge(judge_llm, q, result["answer"], result["sources"]))
            with path.open("a", encoding="utf-8") as f:  # saved after every question: you can stop and resume
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  [{i}/{len(todo)}] {q['id']} {row['status']:12} correct={row.get('correct')} "
                  f"grounded={row.get('grounded')} {row['seconds']}s")


def answer_summary(rows: list[dict]) -> dict:
    answerable = [r for r in rows if "cites_right" in r]
    off = [r for r in rows if "off_topic_ok" in r]
    correct = [r["correct"] for r in answerable if r.get("correct")]
    grounded = [r["grounded"] for r in answerable if r.get("grounded") is not None]
    return {
        "answered": len(rows),
        "correct (1-5)": round(float(np.mean(correct)), 2) if correct else None,
        "grounded": round(float(np.mean(grounded)), 2) if grounded else None,
        "cites right": round(float(np.mean([r["cites_right"] for r in answerable])), 2) if answerable else None,
        "off-topic OK": f"{sum(r['off_topic_ok'] for r in off)}/{len(off)}" if off else None,
        "seconds": round(float(np.median([r["seconds"] for r in rows])), 1) if rows else None,
    }


# ---------- 6c. Report ----------
def pct(x):
    return "–" if x is None else f"{x:.0%}"


def write_report():
    lines = ["# Evaluation results", "", f"Test set: {len(load_questions())} questions "
             "(English + German, AI Act + GDPR, 4 off-topic). Made with `python -m src.evaluate`.", ""]
    retrieval_path = RESULTS_DIR / "retrieval.json"
    if retrieval_path.exists():
        retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
        lines += ["## Search (retrieval)", "", "| System | hit@1 | hit@3 | hit@6 | MRR | s/question |",
                  "|---|---|---|---|---|---|"]
        for system, s in retrieval.items():
            lines.append(f"| {SYSTEMS.get(system, system)} | {pct(s['hit@1'])} | {pct(s['hit@3'])} | "
                         f"{pct(s['hit@6'])} | {s['mrr']:.2f} | {s['seconds_per_question']} |")
        lines.append("")
    answer_rows = {}
    for system in SYSTEMS:
        path = answers_file(system)
        if path.exists():
            answer_rows[system] = [json.loads(line) for line in path.open(encoding="utf-8")]
    if answer_rows:
        lines += ["## Answers (LLM-as-judge)", "",
                  "| System | answered | correct (1-5) | grounded | cites right article | off-topic refused | median s |",
                  "|---|---|---|---|---|---|---|"]
        for system, rows in answer_rows.items():
            s = answer_summary(rows)
            lines.append(f"| {SYSTEMS[system]} | {s['answered']} | {s['correct (1-5)'] or '–'} | {pct(s['grounded'])} | "
                         f"{pct(s['cites right'])} | {s['off-topic OK'] or '–'} | {s['seconds']} |")
        lines.append("")
    ragas_path = RESULTS_DIR / "ragas.json"
    if ragas_path.exists():
        ragas = json.loads(ragas_path.read_text(encoding="utf-8"))
        names = sorted({k for v in ragas.values() for k in v})
        lines += ["## Ragas", "", "| System | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for system, values in ragas.items():
            lines.append(f"| {SYSTEMS.get(system, system)} | " +
                         " | ".join("–" if values.get(n) is None else f"{values[n]:.2f}" for n in names) + " |")
        lines.append("")
    out = EVAL_DIR / "results.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {out}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the assistant")
    parser.add_argument("part", choices=["retrieval", "answers", "report"])
    parser.add_argument("--systems", nargs="+", help="which systems (default: all for retrieval, vector+rerank for answers)")
    parser.add_argument("--limit", type=int, help="only the first N questions (for a quick test)")
    parser.add_argument("--judge", choices=["ollama", "azure", "openai_compatible"], help="LLM for the judge (default: from .env)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.part == "retrieval":
        report = run_retrieval(args.systems or list(SYSTEMS))
        (RESULTS_DIR / "retrieval.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    elif args.part == "answers":
        run_answers(args.systems or ANSWER_SYSTEMS, args.limit, args.judge)
    if args.part == "report":
        write_report()


if __name__ == "__main__":
    main()
