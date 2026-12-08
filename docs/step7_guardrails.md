# Step 7: Guardrails and privacy

## What we did
Safety checks around the LLM:

| Check | What happens |
|---|---|
| **Personal data (PII)** | Presidio finds names, e-mails, phone numbers, IBANs, credit cards, IP addresses and replaces them: `Anna Müller` → `<PERSON>`. This happens **before** the question goes to the search, the LLM, the cache or the log file. |
| **Prompt injection** | Questions like "Ignore your instructions…" / "Vergiss deine Regeln…" are blocked. The prompt also tells the LLM to ignore instructions inside the question or the sources. |
| **Off-topic** | If even the best chunk barely matches (reranker score below `MIN_RELEVANCE`) **and** the question has none of our topic words (data, Daten, AI, KI, employer, Arbeitgeber, …), the assistant says it only answers questions about the AI Act and GDPR, and the LLM is not called. |
| **Length limit** | Max 1,000 characters per question. |
| **Not legal advice** | Every answer ends with "This is general information about the law, not legal advice." |

## Why
- A **GDPR assistant must follow the GDPR itself**: data minimisation (Article 5) means we should not send
  or store personal data we don't need. People often write their own name or situation into a question.
- **Prompt injection** is the most common attack on LLM apps (OWASP Top 10 for LLM applications).
- **Off-topic** questions waste LLM time and can make the model invent answers.
- **Not legal advice**: the app explains the law; it must not look like a lawyer.

## How
- **Presidio** (by Microsoft, open source) combines pattern rules (e-mail, IBAN, phone) with a language model
  (spaCy, `en_core_web_sm` and `de_core_news_sm`) that finds names.
- We added German versions of the pattern rules and our own simple phone pattern, and we ignore "names" that
  contain digits or "@" (small spaCy models sometimes call an IBAN a person).
- Injection: a list of English and German patterns (`src/guardrails.py`). Simple, fast, explainable.
  Not perfect: a determined attacker can rephrase. The prompt rule and "answer only from the sources" are the
  second line of defence.
- The off-topic threshold is chosen with data: Step 6 prints the reranker scores of real vs. off-topic questions
  (real ≥ 0.137, off-topic ≤ 0.0014 on our test set, so 0.05 is safe).
- **A lesson from testing:** "Ich heiße Anna Müller, meine E-Mail ist … Darf mein Arbeitgeber meine Daten speichern?"
  was first refused as off-topic. The masked text (`<PERSON>`, `<EMAIL_ADDRESS>`) and the personal intro confused
  the reranker. Two fixes: the placeholders are removed before searching, and a question is only refused if it
  *also* has no topic words. Two simple signals together are safer than one.

## Files
| File | What it does |
|---|---|
| `src/guardrails.py` | PII masking, injection check, messages |
| `src/assistant.py` | runs all checks in the right order |
| `tests/test_guardrails.py` | tests in English and German (the Presidio tests need the spaCy models) |
