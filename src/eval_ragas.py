"""Step 6 (extra): evaluate the saved answers with Ragas, a popular RAG evaluation library.

Run AFTER `python -m src.evaluate answers`:
  python -m src.eval_ragas                 # all saved answers (slow with a small local LLM)
  python -m src.eval_ragas --limit 10      # quick test

Ragas metrics (0 = bad, 1 = good):
  faithfulness       are the answer's statements supported by the retrieved chunks?
  answer_relevancy   does the answer address the question?
  context_precision  are the useful chunks ranked at the top?

Ragas asks an LLM to check the answers. Small local models sometimes reply in the wrong
format; then a score is missing (NaN). A stronger judge (Azure OpenAI, Step 9) works better:
  python -m src.eval_ragas --judge azure
"""
import argparse
import json
import math
import warnings

from langchain_core.embeddings import Embeddings

from src.evaluate import ANSWER_SYSTEMS, RESULTS_DIR, answers_file, load_questions, write_report

warnings.filterwarnings("ignore", category=DeprecationWarning)


class Bgem3LangChainEmbeddings(Embeddings):
    """Our bge-m3 model with the LangChain embeddings interface (Ragas needs this for answer_relevancy)."""

    def __init__(self):
        from src.pipeline import embed_model

        self.model = embed_model()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        from src.embed import embed_texts

        return embed_texts(self.model, texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_samples(rows: list[dict], questions: dict) -> list[dict]:
    """Only real answers to answerable questions (not refusals, not off-topic)."""
    samples = []
    for row in rows:
        q = questions[row["id"]]
        if q["expected"] and row["status"] == "answered" and row["sources"]:
            samples.append({
                "user_input": q["question"],
                "retrieved_contexts": [s["text"] for s in row["sources"]],
                "response": row["answer"],
                "reference": q["reference"],
            })
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="+", default=ANSWER_SYSTEMS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--judge", choices=["ollama", "azure", "openai_compatible"])
    args = parser.parse_args()

    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy
    from ragas.run_config import RunConfig

    from src.llm import get_llm

    llm = LangchainLLMWrapper(get_llm(args.judge))
    embeddings = LangchainEmbeddingsWrapper(Bgem3LangChainEmbeddings())
    questions = {q["id"]: q for q in load_questions()}
    results_path = RESULTS_DIR / "ragas.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}

    for system in args.systems:
        rows = [json.loads(line) for line in answers_file(system).open(encoding="utf-8")]
        samples = build_samples(rows, questions)[: args.limit]
        print(f"\n{system}: {len(samples)} answers")
        result = evaluate(
            EvaluationDataset.from_list(samples),
            metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference()],
            llm=llm, embeddings=embeddings,
            run_config=RunConfig(timeout=300, max_workers=2),  # small local LLM: go slowly
        )
        table = result.to_pandas()
        means = {}
        for column in ("faithfulness", "answer_relevancy", "llm_context_precision_with_reference"):
            if column in table:
                value = table[column].mean()
                means[column.replace("llm_", "").replace("_with_reference", "")] = (
                    None if value is None or math.isnan(value) else float(value))
        results[system] = means
        print(means)

    results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    write_report()


if __name__ == "__main__":
    main()
