"""The whole assistant in one place. ask.py, the API and the evaluation all use this.

For every question, in this order:
  1. guardrails  (Step 7): too long? prompt injection? mask personal data
  2. cache       (Step 9): asked before? return the saved answer
  3. retrieval   (Step 5): hybrid search + reranker
  4. off-topic   (Step 7): if even the best chunk barely matches, don't call the LLM
  5. generation  (Step 4): the LLM writes the answer with citations
  6. monitoring  (Step 9): Langfuse + local log with time, tokens and cost

ask_stream() yields "events", so the answer can be shown word by word:
  {"type": "token", "text": "..."}                  a piece of the answer
  {"type": "done", "answer": "...", "sources": [...], ...}   everything at the end
"""
import time
from typing import Iterator

from src import config
from src.cache import AnswerCache, make_key
from src.guardrails import NOT_LEGAL_ADVICE, OFF_TOPIC, check_input, for_search, mentions_topic
from src.llm import cost_usd, get_llm, llm_name
from src.rag import DONT_KNOW, RagPipeline, cited_numbers, clean_answer, detect_language
from src.tracing import flush, langfuse_callbacks, log_request


def source_info(doc, number: int, cited: set[int]) -> dict:
    m = doc.metadata
    return {"number": number, "citation": m["citation"], "title": m.get("title", ""), "law": m["law"],
            "type": m.get("type", ""), "article": m.get("number", ""),
            "lang": m["lang"], "score": round(float(m.get("score", 0)), 4), "text": doc.page_content,
            "url": m.get("source_url", ""), "cited": number in cited}


class Assistant:
    def __init__(self, mode: str | None = None, provider: str | None = None, use_cache: bool | None = None,
                 use_guardrails: bool = True, retriever_factory=None, llm=None, cache=None, masker=None):
        self.mode = mode or config.RETRIEVAL_MODE
        self.provider = provider or config.LLM_PROVIDER
        self.use_guardrails = use_guardrails
        self.masker = masker
        if retriever_factory is None:
            from src.pipeline import build_retriever as retriever_factory
        self.retriever_factory = retriever_factory
        self.llm = llm or get_llm(self.provider)
        use_cache = config.CACHE_ENABLED if use_cache is None else use_cache
        self.cache = cache if cache is not None else (AnswerCache(config.CACHE_FILE) if use_cache else None)

    def ask_stream(self, question: str, law: str | None = None, any_lang: bool = False) -> Iterator[dict]:
        start = time.time()
        language = detect_language(question)
        result = {"type": "done", "question": question, "language": language, "mode": self.mode,
                  "llm": llm_name(self.provider), "status": "answered", "sources": [], "cached": False,
                  "pii_found": [], "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                  "note": NOT_LEGAL_ADVICE[language]}

        def finish(answer: str, status: str):
            result.update(answer=answer, status=status, seconds=round(time.time() - start, 2))
            log_request({k: v for k, v in result.items() if k not in ("type", "sources", "answer")}
                        | {"question": result["question"], "n_sources": len(result["sources"])})
            return result

        # 1. guardrails
        if self.use_guardrails:
            check = check_input(question, language, masker=self.masker)
            result["question"], result["pii_found"] = check.question, check.pii_found
            if not check.allowed:
                yield finish(check.message, "blocked")
                return
        question = result["question"]  # from here on, only the masked question is used

        # 2. cache
        key = make_key(question, law=law, any_lang=any_lang, mode=self.mode, llm=result["llm"])
        if self.cache and (saved := self.cache.get(key)):
            result.update(saved, cached=True)
            yield {"type": "token", "text": saved["answer"]}
            yield finish(saved["answer"], saved["status"])
            return

        # 3. retrieval
        step_start = time.time()
        retriever = self.retriever_factory(mode=self.mode, law=law, lang=None if any_lang else language)
        docs = retriever.invoke(for_search(question))
        result["search_seconds"] = round(time.time() - step_start, 2)
        top_score = max((d.metadata["score"] for d in docs), default=0.0)
        result["top_score"] = round(float(top_score), 4)

        # 4. off-topic check: the laws match badly (reranker score) AND no topic words in the question
        if self.mode == "rerank" and (not docs or (top_score < config.MIN_RELEVANCE and not mentions_topic(question))):
            yield finish(OFF_TOPIC[language], "off_topic")
            return
        # leave out weak chunks (less to read for the LLM, less noise). But if even the best chunk is weak,
        # the reranker is unsure: then keep all of them, so the LLM has more to work with.
        if self.mode == "rerank" and top_score >= 0.1:
            docs = [d for i, d in enumerate(docs) if i == 0 or d.metadata["score"] >= config.MIN_SOURCE_SCORE]

        # 5. generation
        rag = RagPipeline(retriever, self.llm)
        step_start = time.time()
        answer = ""
        for piece in rag.stream(question, docs, language, callbacks=langfuse_callbacks()):
            answer += piece
            yield {"type": "token", "text": piece}
        answer = clean_answer(answer, language)
        result["llm_seconds"] = round(time.time() - step_start, 2)
        cited = set(cited_numbers(answer))
        result["sources"] = [source_info(d, i, cited) for i, d in enumerate(docs, start=1)]
        status = "dont_know" if answer == DONT_KNOW[language] else ("answered" if cited else "no_citation")

        # 6. monitoring
        usage = rag.last_usage
        result.update(input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                      cost_usd=round(cost_usd(usage["input_tokens"], usage["output_tokens"], self.provider), 6))
        final = finish(answer, status)
        if self.cache and status in ("answered", "dont_know"):
            self.cache.set(key, {k: final[k] for k in ("answer", "status", "sources", "language", "note")})
        flush()
        yield final

    def ask(self, question: str, law: str | None = None, any_lang: bool = False) -> dict:
        """The same, but returns only the final result."""
        final = None
        for event in self.ask_stream(question, law=law, any_lang=any_lang):
            if event["type"] == "done":
                final = event
        return final
