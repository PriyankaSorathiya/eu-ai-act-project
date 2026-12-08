"""Tests for chunking. Run: pytest"""
from src.chunking import chunk_record, split_paragraphs


def make_record(text, lang="en", kind="article", title="Scope"):
    return {
        "id": f"gdpr-{lang}-{kind}-2", "law": "GDPR", "lang": lang, "type": kind, "number": "2",
        "title": title, "chapter": "CHAPTER I", "text": text, "version": "v", "source_url": "u",
    }


def test_short_article_is_one_chunk():
    chunks = chunk_record(make_record("1. Short text.\n2. More text."))
    assert len(chunks) == 1
    assert chunks[0]["citation"] == "GDPR, Article 2"
    assert chunks[0]["embed_text"].startswith("GDPR, Article 2 – Scope\n")


def test_points_stay_with_their_paragraph():
    paragraphs = split_paragraphs("1. Intro:\n(a) first;\n(b) second.\n2. Next paragraph.")
    assert paragraphs == [("1", "1. Intro:\n(a) first;\n(b) second."), ("2", "2. Next paragraph.")]


def test_long_article_is_cut_between_paragraphs():
    text = "\n".join(f"{i}. " + "word " * 100 for i in range(1, 6))  # 5 paragraphs, ~500 chars each
    chunks = chunk_record(make_record(text), max_chars=1100)
    assert len(chunks) == 3
    assert [c["citation"] for c in chunks] == ["GDPR, Article 2(1)-(2)", "GDPR, Article 2(3)-(4)", "GDPR, Article 2(5)"]
    for chunk in chunks:  # no paragraph is cut in the middle
        assert chunk["text"].count(". word") == len(chunk["paragraphs"])


def test_german_citation_and_numbers():
    text = "(1) " + "Wort " * 200 + "\n(2) " + "Wort " * 200
    chunks = chunk_record(make_record(text, lang="de", title="Anwendungsbereich"), max_chars=1100)
    assert [c["citation"] for c in chunks] == ["DSGVO, Artikel 2(1)", "DSGVO, Artikel 2(2)"]


def test_very_long_paragraph_is_cut_and_nothing_is_lost():
    text = "1. " + " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_record(make_record(text), max_chars=1000)
    assert len(chunks) > 1
    assert all(len(c["text"]) <= 1300 for c in chunks)
    joined = " ".join(c["text"] for c in chunks).replace("\n", " ")
    assert "Sentence number 0 is here." in joined and "Sentence number 199 is here." in joined


def test_tiny_leftover_is_joined_to_previous_chunk():
    text = "1. " + "word " * 250 + "\n2. Last tiny paragraph."
    chunks = chunk_record(make_record(text), max_chars=1300)
    assert len(chunks) == 1  # "2. Last tiny paragraph." did not become its own chunk
