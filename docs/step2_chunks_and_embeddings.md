# Step 2: Chunks and embeddings

## What we did
1. **Chunking:** we cut the 1,170 pieces of law into **2,051 chunks** of at most about 1,500 characters.
2. **Embeddings:** we turn every chunk into a **vector**: a list of 1,024 numbers that describes its meaning.
3. **First search test:** we turn a question into a vector and find the chunks with the most similar vectors.

## Why chunks?
- Some articles are very long (AI Act Article 3 has about 70 definitions and 17,500 characters).
- Search works better on small, focused pieces. If a chunk is about one thing, it is easy to match.
- The LLM later gets only the best few chunks, not whole laws. That is faster, cheaper and more precise.

## How we cut (the rules)
- A recital or a short article stays **one chunk**.
- A long article is cut **between its numbered paragraphs** (`1.`, `2.` or `(1)`, `(2)`).
  A paragraph is never cut in the middle, and points like `(a)`, `(b)` stay with their paragraph.
- Only a very long single paragraph is cut further, between its points or sentences.
- A tiny leftover (like one last point) is joined to the chunk before it.
- Every chunk gets a **citation**, like `AI Act, Article 6(1)-(1b)` or `DSGVO, Artikel 17(2)`.
  This is how the app will show the exact source.
- Every chunk gets a **header** before its text, like
  `GDPR, Article 17(1) – Right to erasure (‘right to be forgotten’)`.
  The header helps the search model: the article title often says what the chunk is about.

## Why embeddings?
Normal search looks for the **same words**. Embeddings find the **same meaning**:
- "delete my data" finds Article 17 "Right to erasure", even with no shared words.
- A German question can find English text, and the other way round.

We use **bge-m3** from Hugging Face because:
- it understands 100+ languages, including German and English, in the same "meaning space",
- it is free and runs on a laptop,
- it can read long texts (up to 8,192 tokens).

## How similarity works
All vectors are made **length 1** (normalized). Then "how similar" is just the **dot product**
of two vectors (= cosine similarity). 1.0 means the same meaning, near 0 means unrelated.

## Files
| File | What it does |
|---|---|
| `src/chunking.py` | `laws.jsonl` → `chunks.jsonl` |
| `src/embed.py` | `chunks.jsonl` → `embeddings.npy` (2,051 × 1,024 numbers) |
| `src/try_search.py` | asks a question and shows the 5 closest chunks |
| `tests/test_chunking.py`, `tests/test_embed_and_search.py` | checks, with a tiny fake model |

## What comes next
In Step 3, the vectors go into **Qdrant**, a vector database. It does the same search as
`try_search.py`, but much faster, and it can filter by law or language.
