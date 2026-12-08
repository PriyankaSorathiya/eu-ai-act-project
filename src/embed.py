"""Step 2b: turn every chunk into a vector (a list of 1024 numbers) with bge-m3.

Run:  python -m src.embed

Input:  data/processed/chunks.jsonl
Output: data/processed/embeddings.npy        (one row of numbers per chunk)
        data/processed/embeddings_info.json  (which model, which chunks)

The first run downloads the model (about 2.3 GB) from Hugging Face.
On a normal laptop without a graphics card this takes about 10-30 minutes.
"""
import hashlib
import json
import time

import numpy as np

from src.config import EMBED_MODEL, PROCESSED_DIR

CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
VECTORS_FILE = PROCESSED_DIR / "embeddings.npy"
INFO_FILE = PROCESSED_DIR / "embeddings_info.json"


def load_model(name: str = EMBED_MODEL):
    # imported here so tests can run without downloading the big model
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name)
    model.max_seq_length = 1024  # our chunks are well below this
    return model


def embed_texts(model, texts: list[str], batch_size: int = 8) -> np.ndarray:
    """Return one vector per text. normalize=True makes all vectors length 1,
    so 'how similar' is simply the dot product (cosine similarity)."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def load_chunks() -> list[dict]:
    return [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_old_vectors(chunks: list[dict], hashes: list[str]) -> dict[str, np.ndarray]:
    """Vectors from an earlier run, by text hash. Chunks whose text did not change are not embedded again."""
    if not (VECTORS_FILE.exists() and INFO_FILE.exists()):
        return {}
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    if info.get("model") != EMBED_MODEL:
        return {}
    vectors = np.load(VECTORS_FILE)
    if "hashes" in info:
        return dict(zip(info["hashes"], vectors))
    # older file from Step 2 (no hashes yet): reuse vectors by chunk id
    by_id = dict(zip(info["chunk_ids"], vectors))
    return {h: by_id[c["chunk_id"]] for c, h in zip(chunks, hashes) if c["chunk_id"] in by_id}


def main():
    chunks = load_chunks()
    hashes = [text_hash(c["embed_text"]) for c in chunks]
    old = load_old_vectors(chunks, hashes)
    todo = [i for i, h in enumerate(hashes) if h not in old]
    print(f"{len(chunks)} chunks: {len(chunks) - len(todo)} already embedded, {len(todo)} to embed")

    start = time.time()
    new = {}
    if todo:
        print(f"Loading model {EMBED_MODEL} ...")
        model = load_model()
        new_vectors = embed_texts(model, [chunks[i]["embed_text"] for i in todo])
        new = {hashes[i]: v for i, v in zip(todo, new_vectors)}
    vectors = np.stack([new.get(h, old.get(h)) for h in hashes]).astype(np.float32)
    minutes = (time.time() - start) / 60

    np.save(VECTORS_FILE, vectors)
    INFO_FILE.write_text(json.dumps({
        "model": EMBED_MODEL,
        "count": len(chunks),
        "dimensions": int(vectors.shape[1]),
        "chunk_ids": [c["chunk_id"] for c in chunks],
        "hashes": hashes,
    }, indent=1), encoding="utf-8")
    print(f"Done in {minutes:.1f} min: {vectors.shape[0]} vectors x {vectors.shape[1]} numbers -> {VECTORS_FILE}")


if __name__ == "__main__":
    main()
