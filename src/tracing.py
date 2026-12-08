"""Step 9: monitoring with Langfuse.

Langfuse records every request: the question (masked), which chunks were found,
the prompt, the answer, how long each part took, the tokens and the cost.
You see it all in the Langfuse website. It is optional: without keys in .env,
nothing is sent anywhere.

We also always write a small local log file (logs/requests.jsonl) with the
masked question, time, tokens and cost, so you can check the app without Langfuse.
"""
import json
import time
from pathlib import Path

from src import config

LOG_FILE = config.ROOT / "logs" / "requests.jsonl"
_langfuse_client = None


def langfuse_enabled() -> bool:
    return bool(config.LANGFUSE_PUBLIC_KEY and config.LANGFUSE_SECRET_KEY)


def langfuse_callbacks() -> list:
    """LangChain callback that sends the LLM call to Langfuse (empty list if Langfuse is off)."""
    global _langfuse_client
    if not langfuse_enabled():
        return []
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    if _langfuse_client is None:
        _langfuse_client = Langfuse(public_key=config.LANGFUSE_PUBLIC_KEY,
                                    secret_key=config.LANGFUSE_SECRET_KEY, host=config.LANGFUSE_HOST)
    return [CallbackHandler(public_key=config.LANGFUSE_PUBLIC_KEY)]


def flush() -> None:
    """Send waiting Langfuse data now (call this before a script ends)."""
    if _langfuse_client is not None:
        _langfuse_client.flush()


def log_request(record: dict, path: Path | None = None) -> None:
    path = path or LOG_FILE  # looked up when called, so tests can point it to a temporary file
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
