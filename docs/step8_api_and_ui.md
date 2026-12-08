# Step 8: API and chat page

## What we did
- A **web API** with **FastAPI**: other programs (a website, an app, another team) can ask questions over HTTP.
- A **chat page** with **Streamlit**: a simple website where people chat with the assistant.

| Endpoint | What it does |
|---|---|
| `GET /health` | Is the API alive? Can it reach Qdrant? Which search mode and LLM? |
| `POST /ask` | `{"question": "...", "law": "GDPR", "any_lang": false}` → the full answer as JSON |
| `POST /ask/stream` | the same, but the answer comes word by word (Server-Sent Events) |

FastAPI also makes a test page automatically: http://localhost:8000/docs

## Why
- **API first:** the assistant is a service. The chat page is just one user of it. Later, anything can use it.
- **Async:** many users at the same time. An `async` endpoint waits for one user's slow LLM answer while it serves
  others. The heavy model work runs in a separate thread (`run_in_threadpool`), so the server never freezes.
- **Streaming:** an LLM answer takes seconds. Showing it word by word feels much faster (like ChatGPT).
- **Input checks for free:** Pydantic checks every request (question not empty, max 1,000 characters, law is
  "AI Act" or "GDPR") and answers with error 422 otherwise.

## How
```
Browser ──> Streamlit chat page (port 8501) ──HTTP──> FastAPI (port 8000) ──> Assistant ──> Qdrant + LLM
```
- `src/api.py` loads the models **once** when the server starts (`lifespan`), not for every question.
- Streaming format: each event is a line `data: {...json...}`: first `{"type": "token", "text": "..."}`
  pieces, then one `{"type": "done", "answer": ..., "sources": [...]}` with everything.
- `ui/app.py` reads these events and shows the answer as it comes, then the sources (✅ = cited) and the note.

## Files
| File | What it does |
|---|---|
| `src/api.py` | the FastAPI app |
| `ui/app.py` | the Streamlit chat page |
| `tests/test_api.py` | tests with a fake assistant (FastAPI's `TestClient`) |
