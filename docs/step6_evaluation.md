# Step 6: Evaluation (measure, don't guess)

## What we did
We wrote **51 test questions** (29 English, 22 German; AI Act and GDPR; 4 off-topic), each with the
article(s) that contain the answer and a short correct answer. Then we measure the assistant in 3 ways
and compare **Step 4 (vector search)** with **Step 5 (hybrid + reranker)** in one table: `eval/results.md`.

## Why
"It looks good" is not enough. With numbers you can:
- show that a change really helps (Step 4 → Step 5),
- find the questions where it fails, and fix them,
- answer the interview question "How do you know it works?"

## How
**6a. Search quality (no LLM, objective, fast)**
For each question: is an expected article in the top results?
- **hit@1 / hit@3 / hit@6**: share of questions where an expected article is in the top 1 / 3 / 6 chunks.
- **MRR** (mean reciprocal rank): 1 if the first chunk is right, ½ if the second, ⅓ if the third ... averaged.

**6b. Answer quality (LLM-as-judge)**
The assistant answers every question. Then a "judge" LLM compares each answer with the correct answer:
- **correct (1–5)**: does it match the reference answer?
- **grounded**: is every statement supported by the sources? (= no hallucination)
- **cites right article**: did the answer cite one of the expected articles? (checked by code, no LLM)
- **off-topic refused**: for the 4 off-topic questions, did it refuse instead of inventing an answer?

**6c. Ragas (optional)**
Ragas is a popular open-source library for RAG evaluation: `faithfulness`, `answer_relevancy`,
`context_precision`. It also uses an LLM as judge. Small local models sometimes reply in the wrong format;
then Ragas shows NaN. A stronger judge (Azure OpenAI, Step 9) works better.

## How the test set was made
- Questions are what real users ask: developers ("Is my chatbot high-risk?"), employees ("Can my employer…"),
  in both languages, some naming an article ("What does Article 22 GDPR say?").
- Every expected article was **checked automatically** against the parsed law text (it exists, in that language,
  and contains a key term of the answer).
- The questions about AI Act Article 5 include the two practices **added in 2026** by the Digital Omnibus.

## Honest limits
- 51 questions is small. Good for comparing versions, not a scientific benchmark.
- An LLM judge can be wrong too. That's why "cites right article" and the retrieval metrics are checked by code.
- The judge is the same small model as the assistant unless you choose `--judge azure`.

## Files
| File | What it does |
|---|---|
| `eval/questions.jsonl` | the 51 test questions |
| `src/evaluate.py` | 6a retrieval, 6b answers + judge, 6c report |
| `src/eval_ragas.py` | Ragas metrics on the saved answers |
| `eval/results.md` | the final table (goes into the README) |
| `tests/test_evaluate.py` | tests for the metric code and the test set |
