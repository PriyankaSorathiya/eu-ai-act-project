"""Step 9: a cache for answers. The same question twice = the second answer is instant and free.

We use SQLite, a small database that is just one file and comes with Python.
The key is the (masked) question + filters + search mode + LLM, so a different
setting never returns an old answer by mistake.
"""
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path


def make_key(question: str, **settings) -> str:
    # "What is an AI system?" and "what is an  AI system" count as the same question
    normalized = re.sub(r"\s+", " ", question.strip().lower()).rstrip("?!. ")
    raw = json.dumps({"q": normalized, **settings}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class AnswerCache:
    def __init__(self, path: Path, max_age_days: float = 30):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, value TEXT, created REAL)")
        self.max_age = max_age_days * 86400

    def get(self, key: str) -> dict | None:
        row = self.db.execute("SELECT value, created FROM answers WHERE key = ?", (key,)).fetchone()
        if row is None or time.time() - row[1] > self.max_age:
            return None
        return json.loads(row[0])

    def set(self, key: str, value: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?)",
                        (key, json.dumps(value, ensure_ascii=False), time.time()))
        self.db.commit()

    def clear(self) -> None:
        self.db.execute("DELETE FROM answers")
        self.db.commit()
