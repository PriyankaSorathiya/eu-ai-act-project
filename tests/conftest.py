"""Shared test settings: tests must never write into your real log file."""
import pytest

import src.tracing


@pytest.fixture(autouse=True)
def temporary_log_file(tmp_path, monkeypatch):
    monkeypatch.setattr(src.tracing, "LOG_FILE", tmp_path / "requests.jsonl")
