# Step 3: Vector database (Qdrant in Docker)

## What we did
We put all 2,051 chunks and their vectors into **Qdrant**, a database made for vectors.
Now we can search all chunks in milliseconds, and **filter** by law, language or type.

## Why a vector database?
In Step 2, `try_search.py` compared the question with every chunk, one by one, in Python.
That works for 2,051 chunks, but not for millions. A vector database:
- searches very fast, even with millions of vectors (it uses a smart index called HNSW),
- **filters** while searching: "only GDPR", "only German", "only articles",
- keeps the data safe on disk, so we don't load files every time,
- can be used by many users at the same time through an API.

We use **Qdrant** because it is open source, free, fast, and popular in German companies.

## Why Docker?
Docker runs programs in a **container**: a closed box with everything the program needs.
- No complicated installation: one command starts Qdrant.
- It works the same on every computer, and later in the cloud (Step 11).
- `docker-compose.yml` describes the box. We fixed the version (`v1.20.0`), so it never changes by surprise.

## How the data looks in Qdrant
Each chunk is one **point**:
| Part | Example |
|---|---|
| id | a UUID made from `gdpr-en-article-17-1` (always the same for the same chunk) |
| vector | 1,024 numbers from bge-m3 |
| payload (labels) | law, lang, type, citation, title, text, source_url, ... |

The labels `law`, `lang` and `type` get an **index**, so filtering on them is fast.
Similarity is **cosine**, the same as in Step 2.

## Files
| File | What it does |
|---|---|
| `docker-compose.yml` | starts Qdrant (port 6333) and saves its data in a Docker volume called `qdrant_data` |
| `src/vector_db.py` | create the collection, upload chunks, search with filters |
| `src/index_qdrant.py` | uploads `chunks.jsonl` + `embeddings.npy` into Qdrant |
| `src/search_qdrant.py` | search from the command line, e.g. `--lang de --law GDPR` |
| `tests/test_vector_db.py` | tests with Qdrant's in-memory mode (no Docker needed) |

## A problem we hit
At first, Qdrant saved its data in a normal Windows folder. On Windows, Docker reaches such folders
through a slow bridge, so Qdrant timed out while building its index. We switched to a
**Docker named volume** (`qdrant_data`), which lives inside Docker and is fast.
You can see it in Docker Desktop under **Volumes**.

## Commands
```
docker compose up -d                      # start Qdrant
python -m src.index_qdrant                # upload the chunks
python -m src.search_qdrant "Recht auf Löschung" --lang de
docker compose down                       # stop Qdrant
```
Dashboard: http://localhost:6333/dashboard
