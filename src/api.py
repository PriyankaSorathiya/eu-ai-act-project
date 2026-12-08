"""Step 8: a web API for the assistant, built with FastAPI.

Start it:   uvicorn src.api:app --port 8000
Try it:     http://localhost:8000/docs   (FastAPI makes this test page automatically)

Endpoints:
  GET  /health      is the API alive? Can it reach Qdrant?
  POST /ask         ask a question, get the full answer as JSON
  POST /ask/stream  ask a question, get the answer word by word (Server-Sent Events)

Why async? The server must handle many users at once. An "async" endpoint can wait
for one user's slow LLM answer while it serves other users. The slow model work runs
in a separate thread (run_in_threadpool), so it never blocks the server.
"""
import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from src.guardrails import MAX_QUESTION_CHARS


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS,
                          examples=["Which AI practices are prohibited?"])
    law: Literal["AI Act", "GDPR"] | None = Field(default=None, description="only search this law")
    any_lang: bool = Field(default=False, description="search English and German texts")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the models once when the server starts (not for every question).
    if getattr(app.state, "assistant", None) is None:
        from src import pipeline
        from src.assistant import Assistant

        assistant = await run_in_threadpool(Assistant)

        def warm_up():  # load the search models now, so the first user doesn't wait for it
            pipeline.embed_model()
            pipeline.bm25_index()
            if assistant.mode == "rerank":
                pipeline.reranker()

        await run_in_threadpool(warm_up)
        app.state.assistant = assistant
    yield


app = FastAPI(title="EU AI Act & GDPR Assistant", version="1.0", lifespan=lifespan,
              description="Answers questions about the EU AI Act and the GDPR, with the exact article. "
                          "Not legal advice.")


@app.get("/health")
async def health(request: Request):
    assistant = request.app.state.assistant
    qdrant_ok = True
    try:
        from src.pipeline import qdrant

        await run_in_threadpool(lambda: qdrant().get_collections())
    except Exception:
        qdrant_ok = False
    return {"status": "ok" if qdrant_ok else "degraded", "qdrant": qdrant_ok,
            "search_mode": assistant.mode, "llm": assistant.provider}


@app.post("/ask")
async def ask(body: AskRequest, request: Request):
    assistant = request.app.state.assistant
    return await run_in_threadpool(assistant.ask, body.question, body.law, body.any_lang)


@app.post("/ask/stream")
async def ask_stream(body: AskRequest, request: Request):
    assistant = request.app.state.assistant

    async def events():
        stream = assistant.ask_stream(body.question, law=body.law, any_lang=body.any_lang)
        async for event in iterate_in_threadpool(stream):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
