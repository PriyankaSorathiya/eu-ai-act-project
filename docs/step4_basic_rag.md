# Step 4: Basic RAG (the first real answers)

## What we did
We built the first working assistant. You ask a question, and it answers **only from the law**,
with the **article it came from**:
```
python -m src.ask "Wann muss ich personenbezogene Daten löschen?"
```

## What RAG means
**RAG = Retrieval-Augmented Generation.** Three parts:
1. **Retrieval:** find the 4 chunks of law that best match the question (Qdrant + bge-m3, Steps 2–3).
2. **Augmented:** put those chunks into the prompt as numbered **SOURCES** `[1]`, `[2]`, ...
3. **Generation:** a local LLM writes the answer from those sources and cites them.

## Why RAG and not just ask an LLM?
- An LLM alone may **invent** law ("hallucinate") or know an **old version**.
  (The AI Act changed in July 2026, after many models were trained.)
- With RAG, the answer comes from the **official, current text**, and every statement has a source
  the user can check.

## The rules we give the LLM (the "prompt")
1. Use ONLY the sources, never your own knowledge.
2. Cite a source number after each statement, like `[1]`.
3. If the sources don't answer the question, say exactly "I don't know ..." (in German or English).
4. Answer in the language of the question.
5. Short and simple, max 150 words.
6. No personal legal advice.

Writing clear rules like this is called **prompt engineering**. Choosing *what* goes into the prompt
(which chunks, in which order, with which labels) is called **context engineering**.

## Design choices
| Choice | Why |
|---|---|
| LLM: **Qwen3 4B Instruct** via **Ollama** (`qwen3:4b-instruct-2507-q4_K_M`) | Free, runs on a laptop (~2.5 GB), good at German. We use the *instruct* version: the plain `qwen3:4b` is a "thinking" model that first writes long reasoning, which is slow. If a thinking model is used anyway, the code hides everything up to `</think>`. |
| `temperature = 0` | The same question gives the same answer. Good for law, and for testing. |
| 4 chunks (weak ones left out) | Enough context for most questions. Fewer chunks = faster on a laptop and less noise for a small model. We started with 6; the extra, weakly matching chunks made the model mix in wrong facts and doubled the waiting time. |
| Sources in the **question's language** | A German question gets German law text, so a small model doesn't have to translate. `--any-lang` turns this off. |
| No chunks found → "I don't know" **without** calling the LLM | Saves time and can't hallucinate. |
| Sources list shows `*` for the ones the answer used | The user sees what the answer is based on. |
| **LangChain**: a custom `LawRetriever` + an LCEL chain `prompt | llm | parser` | Standard building blocks; easy to swap the LLM (Step 9) or the retriever (Step 5). |

## Files
| File | What it does |
|---|---|
| `src/rag.py` | retriever, prompt, LLM, citations |
| `src/ask.py` | ask from the command line; the answer appears word by word (streaming) |
| `tests/test_rag.py` | tests with a fake LLM (no Ollama needed) |

## Known limits (we improve these later)
- Pure vector search can miss exact words like "Article 22" → **Step 5** (hybrid search + reranker).
- We don't measure quality yet → **Step 6** (50 test questions).
- No protection against personal data or tricky prompts yet → **Step 7**.
