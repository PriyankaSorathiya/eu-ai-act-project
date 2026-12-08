"""Step 2a: cut the laws into chunks (small pieces) for search.

Run:  python -m src.chunking

Input:  data/processed/laws.jsonl     (from Step 1)
Output: data/processed/chunks.jsonl

Rules:
- A recital is usually short, so it stays one chunk.
- A short article stays one chunk.
- A long article is cut between its numbered paragraphs ("1.", "2." or "(1)", "(2)"),
  so a paragraph is never cut in the middle. Points like "(a)" stay with their paragraph.
- Only a very long single paragraph is cut further, between sentences.
- Every chunk remembers where it came from, e.g. "AI Act, Article 6(2)",
  so the app can show the exact source later.
"""
import json
import re
from collections import Counter

from src.config import PROCESSED_DIR

MAX_CHARS = 1500  # about 350-450 tokens: small enough to be precise, big enough to make sense
MIN_CHARS = 300   # a smaller leftover piece is joined to the chunk before it

# "1. text" (English articles) or "(1) text" (German articles, English definitions)
PARAGRAPH_START = re.compile(r"^(?:(\d+[a-z]?)\.|\((\d+[a-z]?)\))\s")
SENTENCE_END = re.compile(r"(?<=[.;:!?])\s+")

TYPE_NAMES = {
    "en": {"article": "Article", "recital": "Recital", "annex": "Annex"},
    "de": {"article": "Artikel", "recital": "Erwägungsgrund", "annex": "Anhang"},
}
LAW_NAMES = {"en": {"AI Act": "AI Act", "GDPR": "GDPR"}, "de": {"AI Act": "KI-Verordnung", "GDPR": "DSGVO"}}


def split_paragraphs(text: str) -> list[tuple[str, str]]:
    """Group the lines of an article into paragraphs: [(number, text), ...]."""
    paragraphs = []
    for line in text.split("\n"):
        match = PARAGRAPH_START.match(line)
        if match or not paragraphs:
            number = (match.group(1) or match.group(2)) if match else ""
            paragraphs.append([number, line])
        else:
            paragraphs[-1][1] += "\n" + line  # a point like "(a)" belongs to the paragraph above
    return [(n, t) for n, t in paragraphs]


def split_long(text: str, max_chars: int) -> list[str]:
    """Cut one very long paragraph: first between its points (lines), then between sentences."""
    units = []
    for line in text.split("\n"):
        if len(line) <= max_chars:
            units.append(line)
        else:
            units += SENTENCE_END.split(line)
    parts, current = [], ""
    for unit in units:
        if current and len(current) + len(unit) + 1 > max_chars:
            parts.append(current)
            current = unit
        else:
            current = f"{current}\n{unit}" if current else unit
    if current:
        parts.append(current)
    return parts


def pack(paragraphs: list[tuple[str, str]], max_chars: int) -> list[tuple[list[str], str]]:
    """Put paragraphs together into chunks of at most max_chars."""
    chunks = []  # each: (paragraph numbers, text)
    numbers, texts, size = [], [], 0
    for number, text in paragraphs:
        if len(text) > max_chars:  # one paragraph alone is too long
            if texts:
                chunks.append((numbers, "\n".join(texts)))
                numbers, texts, size = [], [], 0
            for part in split_long(text, max_chars):
                chunks.append(([number] if number else [], part))
            continue
        if texts and size + len(text) > max_chars:
            chunks.append((numbers, "\n".join(texts)))
            numbers, texts, size = [], [], 0
        if number:
            numbers.append(number)
        texts.append(text)
        size += len(text) + 1
    if texts:
        chunks.append((numbers, "\n".join(texts)))
    return chunks


def merge_small(pieces: list[tuple[list[str], str]], max_chars: int) -> list[tuple[list[str], str]]:
    """Join a tiny leftover piece (like one last point "(j) ...") to the piece before it."""
    merged = []
    for numbers, text in pieces:
        if merged and len(text) < MIN_CHARS and len(merged[-1][1]) + len(text) <= max_chars * 1.3:
            old_numbers, old_text = merged[-1]
            new_numbers = old_numbers + [n for n in numbers if n not in old_numbers]
            merged[-1] = (new_numbers, old_text + "\n" + text)
        else:
            merged.append((numbers, text))
    return merged


def make_citation(record: dict, numbers: list[str]) -> str:
    """'AI Act, Article 6(1)-(3)' or 'DSGVO, Artikel 17(1)'."""
    lang = record["lang"]
    law = LAW_NAMES[lang][record["law"]]
    kind = TYPE_NAMES[lang][record["type"]]
    citation = f"{law}, {kind} {record['number']}"
    if numbers:
        citation += f"({numbers[0]})" if len(numbers) == 1 else f"({numbers[0]})-({numbers[-1]})"
    return citation


def chunk_record(record: dict, max_chars: int = MAX_CHARS) -> list[dict]:
    if len(record["text"]) <= max_chars:
        pieces = [([], record["text"])]
    else:
        pieces = merge_small(pack(split_paragraphs(record["text"]), max_chars), max_chars)

    chunks = []
    for i, (numbers, text) in enumerate(pieces, start=1):
        citation = make_citation(record, numbers)
        # The header gives the search model context: which law, which article, what it is about.
        header = citation + (f" – {record['title']}" if record["title"] else "")
        chunks.append({
            "chunk_id": f"{record['id']}-{i}",
            "parent_id": record["id"],
            "citation": citation,
            "law": record["law"],
            "lang": record["lang"],
            "type": record["type"],
            "number": record["number"],
            "paragraphs": numbers,
            "title": record["title"],
            "chapter": record["chapter"],
            "text": text,
            "embed_text": f"{header}\n{text}",
            "version": record["version"],
            "source_url": record["source_url"],
        })
    return chunks


def main():
    laws_file = PROCESSED_DIR / "laws.jsonl"
    records = [json.loads(line) for line in laws_file.open(encoding="utf-8")]
    chunks = [chunk for record in records for chunk in chunk_record(record)]

    out = PROCESSED_DIR / "chunks.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    sizes = sorted(len(c["text"]) for c in chunks)
    print(f"{len(records)} pieces of law -> {len(chunks)} chunks, saved to {out}")
    print(f"Chunk size in characters: smallest {sizes[0]}, middle {sizes[len(sizes) // 2]}, biggest {sizes[-1]}")
    counts = Counter((c["law"], c["lang"]) for c in chunks)
    for (law, lang), n in sorted(counts.items()):
        print(f"  {law:7} {lang}: {n} chunks")


if __name__ == "__main__":
    main()
