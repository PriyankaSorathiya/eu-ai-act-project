# Evaluation results

Test set: 51 questions (English + German, AI Act + GDPR, 4 off-topic). Made with `python -m src.evaluate`.

## Search (retrieval)

| System | hit@1 | hit@3 | hit@6 | MRR | s/question |
|---|---|---|---|---|---|
| Step 4: vector search | 57% | 94% | 98% | 0.76 | 2.02 |
| Step 5: hybrid (BM25 + vector + article lookup) | 51% | 91% | 98% | 0.71 | 0.47 |
| Step 5: hybrid + reranker | 60% | 91% | 98% | 0.74 | 3.84 |
| LlamaIndex fusion (vector + BM25) | 43% | 77% | 96% | 0.63 | 0.91 |

## Answers (LLM-as-judge)

| System | answered | correct (1-5) | grounded | cites right article | off-topic refused | median s |
|---|---|---|---|---|---|---|
| Step 4: vector search | 5 | 4.2 | 80% | 100% | – | 82.6 |
| Step 5: hybrid + reranker | 5 | 4.2 | 100% | 100% | – | 267.1 |
