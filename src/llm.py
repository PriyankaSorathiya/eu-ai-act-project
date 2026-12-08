"""Step 9: one switch for the LLM: Ollama (free, on your laptop) or Azure OpenAI (cloud).

Set LLM_PROVIDER in .env to "ollama" or "azure". The rest of the code does not change.
This is possible because LangChain gives both the same interface (a "chat model").
"""
import os

from src import config


def llm_name(provider: str | None = None) -> str:
    provider = provider or config.LLM_PROVIDER
    model = {"azure": config.AZURE_OPENAI_DEPLOYMENT, "openai_compatible": config.OPENAI_MODEL}.get(
        provider, config.OLLAMA_MODEL)
    return f"{provider}:{model}"


def get_llm(provider: str | None = None, model: str | None = None):
    provider = provider or config.LLM_PROVIDER
    temperature = os.getenv("LLM_TEMPERATURE", "0")  # empty or "default" = use the model's default
    if temperature.strip().lower() in ("", "default"):
        temperature = ""

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        model = model or config.OLLAMA_MODEL
        options = {"model": model, "base_url": config.OLLAMA_URL, "num_ctx": config.OLLAMA_NUM_CTX}
        if temperature != "":
            options["temperature"] = float(temperature)
        if model.startswith("qwen3") and "instruct" not in model:
            options["reasoning"] = False  # ask hybrid Qwen3 models not to "think out loud" first
        return ChatOllama(**options)

    if provider == "azure":
        from langchain_openai import AzureChatOpenAI

        missing = [name for name in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT")
                   if not getattr(config, name)]
        if missing:
            raise RuntimeError(f"LLM_PROVIDER=azure, but these settings are empty in .env: {', '.join(missing)}")
        options = {
            "azure_endpoint": config.AZURE_OPENAI_ENDPOINT,
            "api_key": config.AZURE_OPENAI_API_KEY,
            "azure_deployment": model or config.AZURE_OPENAI_DEPLOYMENT,
            "api_version": config.AZURE_OPENAI_API_VERSION,
            "stream_usage": True,  # report token counts, also when streaming
        }
        if temperature != "":
            options["temperature"] = float(temperature)
        return AzureChatOpenAI(**options)

    if provider == "openai_compatible":
        from langchain_openai import ChatOpenAI

        if not (config.OPENAI_API_KEY and config.OPENAI_MODEL):
            raise RuntimeError("LLM_PROVIDER=openai_compatible needs OPENAI_API_KEY and OPENAI_MODEL in .env")
        options = {"base_url": config.OPENAI_BASE_URL, "api_key": config.OPENAI_API_KEY,
                   "model": model or config.OPENAI_MODEL, "stream_usage": True}
        if temperature != "":
            options["temperature"] = float(temperature)
        return ChatOpenAI(**options)

    raise ValueError(f"Unknown LLM_PROVIDER {provider!r}: use 'ollama', 'azure' or 'openai_compatible'")


def cost_usd(input_tokens: int, output_tokens: int, provider: str | None = None) -> float:
    """Ollama is free. For Azure, use the prices from .env (US dollars per 1 million tokens)."""
    if (provider or config.LLM_PROVIDER) == "ollama":
        return 0.0
    return (input_tokens * config.PRICE_INPUT_PER_M + output_tokens * config.PRICE_OUTPUT_PER_M) / 1_000_000
