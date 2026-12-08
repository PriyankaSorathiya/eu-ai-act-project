"""Tests for the RAG pipeline with a fake LLM and fake search results (no Ollama or Qdrant needed)."""
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.rag import DONT_KNOW, RagPipeline, cited_numbers, detect_language, format_sources

DOCS = [
    Document(page_content="1. The data subject shall have the right to erasure ...",
             metadata={"citation": "GDPR, Article 17(1)", "title": "Right to erasure", "score": 0.7}),
    Document(page_content="Personal data should be kept no longer than necessary ...",
             metadata={"citation": "GDPR, Recital 39", "title": "", "score": 0.6}),
]


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, question):
        return self.docs


def test_detect_language():
    assert detect_language("Wann muss ich Daten löschen?") == "de"
    assert detect_language("When do I have to delete data?") == "en"
    assert detect_language("What is the best pizza in Würzburg?") == "en"   # umlaut in a place name
    assert detect_language("I am Anna Müller. Can my employer keep my data?") == "en"
    assert detect_language("Was regelt Artikel 4 der KI-Verordnung?") == "de"
    assert detect_language("Wie hoch sind die Bußgelder?") == "de"


def test_format_sources_numbers_each_chunk():
    text = format_sources(DOCS)
    assert text.startswith("[1] GDPR, Article 17(1) – Right to erasure\n1. The data subject")
    assert "\n\n[2] GDPR, Recital 39\n" in text


def test_cited_numbers():
    assert cited_numbers("You can ask for erasure [1]. Data is kept short [2][1].") == [1, 2]
    assert cited_numbers("No sources here.") == []


def test_answer_with_fake_llm_and_citations():
    llm = FakeListChatModel(responses=["You can ask the controller to delete your data [1]."])
    rag = RagPipeline(FakeRetriever(DOCS), llm)
    result = rag.answer("When can I ask to delete my data?")
    assert result["language"] == "en"
    assert result["answer"].endswith("[1].")
    assert [d.metadata["citation"] for d in result["cited"]] == ["GDPR, Article 17(1)"]


def test_prompt_contains_rules_sources_and_question():
    rag = RagPipeline(FakeRetriever(DOCS), FakeListChatModel(responses=["x"]))
    messages = rag.chain.first.invoke(rag._inputs("Wann löschen?", DOCS, "de")).to_messages()
    system, user = messages[0].content, messages[1].content
    assert "ONLY the information in the SOURCES" in system
    assert DONT_KNOW["de"] in system and "Answer in German" in system
    assert "[1] GDPR, Article 17(1)" in user and "QUESTION: Wann löschen?" in user


def test_no_sources_means_i_dont_know_without_calling_llm():
    llm = FakeListChatModel(responses=[])  # would fail if it were called
    rag = RagPipeline(FakeRetriever([]), llm)
    result = rag.answer("What is the capital of France?")
    assert result["answer"] == DONT_KNOW["en"]
    assert result["cited"] == []


def test_citation_numbers_outside_the_sources_are_ignored():
    llm = FakeListChatModel(responses=["Something [7]."])
    result = RagPipeline(FakeRetriever(DOCS), llm).answer("Question?")
    assert result["cited"] == []


def test_thinking_text_is_hidden():
    from src.rag import ThinkingFilter, is_thinking_model

    assert is_thinking_model("qwen3:4b") and not is_thinking_model("qwen3:4b-instruct-2507-q4_K_M")
    # a thinking model that writes only the closing tag (like qwen3:4b-thinking-2507)
    f = ThinkingFilter(expect_thinking=True)
    pieces = ["Okay, let's ", "check [4] and [5]...", "</th", "ink>\n\nAnswer ", "[1]."]
    assert "".join(f.feed(p) for p in pieces) + f.finish() == "Answer [1]."
    # a normal model that starts with <think>
    f = ThinkingFilter(expect_thinking=False)
    assert "".join(f.feed(p) for p in ["<think>hmm", "</think>", "Hello [1]"]) + f.finish() == "Hello [1]"
    # a normal model without thinking: text passes at once
    f = ThinkingFilter(expect_thinking=False)
    assert f.feed("Hello") == "Hello" and f.feed(" [1]") == " [1]" and f.finish() == ""
    # thinking expected but none came: the text is shown at the end
    f = ThinkingFilter(expect_thinking=True)
    assert f.feed("Just an answer [1].") == "" and f.finish() == "Just an answer [1]."


def test_answer_without_thinking_and_right_citations():
    llm = FakeListChatModel(responses=["<think>Sources [2] and [1] look useful.</think>\nDelete it [1]."])
    result = RagPipeline(FakeRetriever(DOCS), llm).answer("When must data be deleted?")
    assert result["answer"] == "Delete it [1]."
    assert [d.metadata["citation"] for d in result["cited"]] == ["GDPR, Article 17(1)"]


def test_dont_know_sentence_is_removed_from_a_real_answer():
    from src.rag import DONT_KNOW, clean_answer

    mixed = "Sie müssen die Daten löschen [2].\n\n" + DONT_KNOW["de"]
    assert clean_answer(mixed, "de") == "Sie müssen die Daten löschen [2]."
    assert clean_answer(DONT_KNOW["en"], "en") == DONT_KNOW["en"]  # a real "I don't know" stays


def test_dont_know_tail_is_not_shown_while_streaming():
    from src.rag import DONT_KNOW, DontKnowTailFilter

    f = DontKnowTailFilter()
    pieces = ["Ja, das ist erlaubt ", "[1].", "\n\n", "Das weiß ", "ich nicht. Die Texte ..."]
    assert "".join(f.feed(p) for p in pieces) + f.finish() == "Ja, das ist erlaubt [1]."
    # a normal second paragraph is still shown
    f = DontKnowTailFilter()
    pieces = ["First point [1].", "\n\n", "Second ", "point [2]."]
    assert "".join(f.feed(p) for p in pieces) + f.finish() == "First point [1].\n\nSecond point [2]."
    # a real "I don't know" alone (no citations before it) is shown
    f = DontKnowTailFilter()
    assert "".join(f.feed(p) for p in [DONT_KNOW["en"][:10], DONT_KNOW["en"][10:]]) + f.finish() == DONT_KNOW["en"]
