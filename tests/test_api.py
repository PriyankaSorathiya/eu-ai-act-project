"""Tests for the FastAPI app (Step 8), with a fake assistant (no models, no Docker)."""
import json

from fastapi.testclient import TestClient

from src.api import app


class FakeAssistant:
    mode, provider = "rerank", "ollama"

    def ask_stream(self, question, law=None, any_lang=False):
        yield {"type": "token", "text": "Erasure "}
        yield {"type": "token", "text": "[1]."}
        yield {"type": "done", "answer": "Erasure [1].", "status": "answered", "question": question,
               "law": law, "sources": [{"number": 1, "citation": "GDPR, Article 17(1)", "cited": True}]}

    def ask(self, question, law=None, any_lang=False):
        return list(self.ask_stream(question, law, any_lang))[-1]


def client():
    app.state.assistant = FakeAssistant()
    return TestClient(app)


def test_health():
    with client() as c:
        body = c.get("/health").json()
    assert body["search_mode"] == "rerank" and "qdrant" in body


def test_ask_returns_answer_and_sources():
    with client() as c:
        response = c.post("/ask", json={"question": "Can I ask for erasure?", "law": "GDPR"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Erasure [1]." and body["law"] == "GDPR"
    assert body["sources"][0]["citation"] == "GDPR, Article 17(1)"


def test_ask_stream_sends_events_word_by_word():
    with client() as c:
        response = c.post("/ask/stream", json={"question": "Can I ask for erasure?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert [e["type"] for e in events] == ["token", "token", "done"]


def test_bad_requests_are_rejected():
    with client() as c:
        assert c.post("/ask", json={"question": ""}).status_code == 422
        assert c.post("/ask", json={"question": "x" * 5000}).status_code == 422
        assert c.post("/ask", json={"question": "ok?", "law": "Tax law"}).status_code == 422
