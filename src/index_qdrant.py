"""Step 3a: put all chunks and their vectors into Qdrant.

First start Qdrant:  docker compose up -d
Then run:            python -m src.index_qdrant

It takes the files from Step 2 (chunks.jsonl + embeddings.npy) and uploads them.
Running it again replaces the old data, so it is always up to date.
"""
import json
import sys

import numpy as np

from src.config import QDRANT_COLLECTION, QDRANT_URL
from src.embed import INFO_FILE, VECTORS_FILE, load_chunks
from src.vector_db import create_collection, get_client, upload_chunks


def main():
    chunks = load_chunks()
    vectors = np.load(VECTORS_FILE)
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    if info["chunk_ids"] != [c["chunk_id"] for c in chunks]:
        sys.exit("The chunks changed after embedding. Run: python -m src.embed")

    client = get_client()
    try:
        client.get_collections()
    except Exception:
        sys.exit(f"Cannot reach Qdrant at {QDRANT_URL}. Is Docker running? Start it with: docker compose up -d")

    print(f"Creating collection '{QDRANT_COLLECTION}' ({vectors.shape[1]} numbers per vector) ...")
    create_collection(client, size=vectors.shape[1])

    print(f"Uploading {len(chunks)} chunks ...")
    upload_chunks(client, chunks, vectors)

    count = client.count(QDRANT_COLLECTION, exact=True).count
    print(f"Done: {count} chunks are in Qdrant.")
    print("Look at them in your browser: http://localhost:6333/dashboard")


if __name__ == "__main__":
    main()
