"""Tests for the LLM switch (Step 9). Nothing is sent anywhere: we only build the clients."""
import pytest

from src import config, llm


def test_ollama_is_default_and_free():
    model = llm.get_llm("ollama")
    assert type(model).__name__ == "ChatOllama"
    assert llm.cost_usd(1_000_000, 1_000_000, "ollama") == 0


def test_azure_needs_settings(monkeypatch):
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", "")
    with pytest.raises(RuntimeError, match="AZURE_OPENAI_ENDPOINT"):
        llm.get_llm("azure")


def test_azure_client_and_cost(monkeypatch):
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(config, "AZURE_OPENAI_DEPLOYMENT", "gpt-5.4-mini")
    monkeypatch.setattr(config, "PRICE_INPUT_PER_M", 0.4)
    monkeypatch.setattr(config, "PRICE_OUTPUT_PER_M", 1.6)
    model = llm.get_llm("azure")
    assert type(model).__name__ == "AzureChatOpenAI" and model.deployment_name == "gpt-5.4-mini"
    assert llm.llm_name("azure") == "azure:gpt-5.4-mini"
    assert llm.cost_usd(1_000_000, 500_000, "azure") == pytest.approx(0.4 + 0.8)


def test_openai_compatible_backup(monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(config, "OPENAI_MODEL", "llama-3.3-70b-versatile")
    assert type(llm.get_llm("openai_compatible")).__name__ == "ChatOpenAI"


def test_unknown_provider():
    with pytest.raises(ValueError):
        llm.get_llm("something")
