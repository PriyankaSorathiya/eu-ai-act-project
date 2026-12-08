# ⚖️ EU AI Act & GDPR Assistant

Ask a question about the **EU AI Act** or the **GDPR** in **English or German**, and get a short answer
with the **exact article it comes from**.

Built on the official EUR-Lex texts, including the **2026 amendment of the AI Act** (Regulation (EU) 2026/1744).

> **Live demo:** _add your Azure link here (Step 11)_ · **Not legal advice.**

<!-- Step 12: record a 30-60 s GIF of the chat page, save it as docs/demo.gif,
     then remove these comment marks around the next line:
![Demo](docs/demo.gif)
-->

## What it does
- **Bilingual:** questions and law texts in English and German; a German question can find English text and the other way round.
- **Exact citations:** every statement ends with a source number; the sources list shows e.g. `GDPR, Article 17(1)` with a link to EUR-Lex.
- **Says "I don't know"** when the law texts don't answer the question, and refuses off-topic questions.
- **Better search:** hybrid search (BM25 + vectors), exact article lookup ("Article 22 GDPR") and a reranker.
- **Privacy by design:** personal data (names, e-mails, phone numbers, IBANs …) is masked with Presidio *before* it reaches the LLM, the cache or the logs.
- **Measured, not guessed:** 51 test questions, retrieval metrics, LLM-as-judge and Ragas.
- **Production basics:** FastAPI with streaming, Streamlit chat page, Langfuse monitoring, answer cache, Ollama ↔ Azure OpenAI switch, Docker, GitHub Actions, Azure Container Apps.

## Architecture
```mermaid
flowchart LR
    U[User] --> UI[Streamlit chat page]
    UI -->|HTTP, streaming| API[FastAPI]
    API --> G[Guardrails<br/>Presidio PII masking<br/>prompt-injection check]
    G --> C{Cache}
    C -->|new question| R[Hybrid retriever]
    R --> V[(Qdrant<br/>bge-m3 vectors)]
    R --> B[BM25 keyword search<br/>+ article lookup]
    V --> RR[Reranker]
    B --> RR
    RR -->|top 6 chunks| LLM[LLM<br/>Ollama Qwen3 / Azure OpenAI]
    LLM -->|answer + citations| API
    API -.-> LF[Langfuse + log]

    subgraph Offline data pipeline
      E[EUR-Lex HTML<br/>EN + DE] --> P[Parse into articles,<br/>recitals, annexes] --> CH[Chunk by paragraph] --> EM[Embed with bge-m3] --> V
    end
```

## Results
_Run `python -m src.evaluate retrieval`, `answers` and `report`, then paste the tables from `eval/results.md` here (Step 12)._

| System | hit@3 | MRR | correct (1-5) | grounded | cites right article |
|---|---|---|---|---|---|
| Step 4: vector search | – | – | – | – | – |
| Step 5: hybrid + reranker | – | – | – | – | – |

## Tech stack
| Area | Tools |
|---|---|
| Data | EUR-Lex HTML, BeautifulSoup, lxml |
| Embeddings, reranking | Hugging Face `BAAI/bge-m3`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, sentence-transformers |
| Search | Qdrant, BM25 (rank-bm25), Reciprocal Rank Fusion; LlamaIndex for comparison |
| RAG | LangChain (LCEL), Ollama (Qwen3 4B), Azure OpenAI |
| Evaluation | own retrieval metrics, LLM-as-judge, Ragas |
| Guardrails | Microsoft Presidio + spaCy (EN/DE), injection patterns |
| Serving | FastAPI (async, Server-Sent Events), Streamlit |
| Ops | Langfuse, SQLite cache, Docker, docker-compose, pytest, GitHub Actions, Azure Container Apps, Qdrant Cloud |

## Quick start (Windows, PowerShell)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download de_core_news_sm
copy .env.example .env
ollama pull qwen3:4b-instruct-2507-q4_K_M

docker compose up -d                 # Qdrant
python -m src.download_laws          # Step 1
python -m src.parse_laws
python -m src.chunking               # Step 2
python -m src.embed
python -m src.index_qdrant           # Step 3
python -m src.ask "Which AI practices are prohibited?"
```
Everything in Docker: `docker compose --profile app up -d --build` → chat page on http://localhost:8501.

## How it was built, step by step
Each step has a short note: what, why and how.

| Step | Topic |
|---|---|
| 1 | [Get the laws](docs/step1_get_the_laws.md) |
| 2 | [Chunks and embeddings](docs/step2_chunks_and_embeddings.md) |
| 3 | [Vector database (Qdrant in Docker)](docs/step3_vector_database.md) |
| 4 | [Basic RAG](docs/step4_basic_rag.md) |
| 5 | [Better search: hybrid + reranker](docs/step5_better_search.md) |
| 6 | [Evaluation](docs/step6_evaluation.md) |
| 7 | [Guardrails and privacy](docs/step7_guardrails.md) |
| 8 | [API and chat page](docs/step8_api_and_ui.md) |
| 9 | [Monitoring, cost, LLM switch](docs/step9_monitoring_and_cost.md) |
| 10 | [Docker, tests, CI/CD](docs/step10_docker_tests_ci.md) |
| 11 | [Deploy to Azure](docs/step11_deploy_azure.md) |
| 12 | [README and demo](docs/step12_readme_and_demo.md) |

## Project structure
```
src/            code (one file per job; see the docs above)
ui/             Streamlit chat page
tests/          pytest tests (run: pytest -q)
eval/           test questions and results
deploy/         Azure deployment script
docs/           step-by-step notes
data/processed/laws.jsonl   the parsed laws (other data files are made by the scripts)
```

## Data source and disclaimer
Law texts: © European Union, https://eur-lex.europa.eu. Only the official texts published in the Official
Journal of the EU are authentic. This project gives general information, **not legal advice**.
