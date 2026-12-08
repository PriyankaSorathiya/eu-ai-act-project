# Step 9: Monitoring, cost control and switching the LLM

## What we did
| Part | What it does |
|---|---|
| **Langfuse** | Records every LLM call: prompt, answer, time, tokens, cost. You see it on the Langfuse website. Optional. |
| **Local log** | `logs/requests.jsonl`: one line per question (masked question, status, seconds, tokens, cost). Always on. |
| **Cache** | The same question again (same settings) → the saved answer comes back instantly, without calling the LLM. |
| **LLM switch** | `LLM_PROVIDER=ollama` (free, laptop) or `azure` (Azure OpenAI) or `openai_compatible` (backup, e.g. Groq). |

## Why
- **Monitoring ("observability"):** in production you must see what happens: slow answers, errors, cost.
  Without it you only hear about problems from angry users.
- **Cost control:** cloud LLMs cost money per token. The cache saves repeated questions for free; the log and
  Langfuse show where the money goes.
- **Switching the LLM** without changing code: develop for free with Ollama, use a stronger model in the cloud.
  Companies also switch providers for price, quality or data-protection reasons.

## How
- **Langfuse:** a LangChain "callback" (`src/tracing.py`) sends each LLM call to Langfuse. Only the **masked**
  question is ever sent (Step 7 runs first). If the keys in `.env` are empty, nothing is sent.
- **Cache:** SQLite (one file, `data/cache.sqlite`). The key is a hash of the normalized question + law filter +
  search mode + LLM, so a different setting never returns an old answer. Answers expire after 30 days.
  Only good answers are cached (not errors or answers without citations).
- **Switch:** LangChain gives Ollama, Azure OpenAI and OpenAI-compatible APIs the **same interface**, so
  `src/llm.py` is the only place that knows which one is used.
- **Cost:** tokens × your prices from `.env` (`PRICE_INPUT_PER_M`, `PRICE_OUTPUT_PER_M`, from the Azure
  price page). Ollama costs $0.

## About Azure OpenAI on a student account
Azure for Students does not always allow Azure OpenAI: some student subscriptions get no model quota or a
policy block. If that happens, ask for quota (see the run guide) or use the backup
`LLM_PROVIDER=openai_compatible` with a free Groq key. The code is the same.

## Files
| File | What it does |
|---|---|
| `src/llm.py` | the LLM switch and the cost calculation |
| `src/cache.py` | the answer cache |
| `src/tracing.py` | Langfuse + the local log |
| `tests/test_llm.py`, `tests/test_assistant.py` | tests |
