# Step 12: README and demo

## What we do
Make the GitHub page explain the project in **one minute**: what it does, how it works (a picture),
how good it is (the evaluation table), and a short demo GIF.

## Why
Recruiters and hiring managers often spend about a minute on a GitHub project. They look at:
1. **What problem does it solve?** (first 2 lines)
2. **Does it work?** (demo GIF, live link)
3. **Can this person engineer, not just prompt?** (architecture, evaluation numbers, tests, CI, Docker)

## How
- `README.md` already has the structure, the architecture diagram and the tech list.
- The architecture picture is written in **Mermaid** (text that GitHub draws as a diagram automatically),
  so you can change it like code.
- After Step 6, paste the tables from `eval/results.md` into the README and write 2 honest sentences
  (what improved, what still fails).
- Record a 30–60 second GIF of the chat page with ScreenToGif and save it as `docs/demo.gif`.

## Talking about it in an interview (short version)
"I built a bilingual RAG assistant for the EU AI Act and GDPR. It parses the official EUR-Lex texts, including the
2026 amendment, into articles and recitals, uses hybrid search with a reranker, and every answer cites the exact
article. I evaluated it on 51 questions: hybrid search with reranking improved hit@3 from X to Y. It masks personal
data with Presidio before anything reaches the LLM, and runs with FastAPI, Docker, GitHub Actions and Azure."
