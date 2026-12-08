"""Talking to the Qdrant vector database: create the collection, upload chunks, search.

A "collection" in Qdrant is like a table. Each "point" in it has:
- an id,
- a vector (our 1,024 numbers from bge-m3),
- a payload (the labels: law, language, citation, text, ...).
"""
import uuid

import numpy as np
from qdrant_client import QdrantClient, models

from src.config import QDRANT_API_KEY, QDRANT_COLLECTION, QDRANT_URL

# Labels we want to filter on. An index makes filtering fast.
FILTER_FIELDS = ["law", "lang", "type"]


def get_client(url: str = QDRANT_URL) -> QdrantClient:
    # timeout=60: give Qdrant up to 60 seconds for slow jobs like building an index
    return QdrantClient(url=url, api_key=QDRANT_API_KEY, timeout=60, check_compatibility=False)


def point_id(chunk_id: str) -> str:
    """Qdrant needs numbers or UUIDs as ids. We make a UUID that is always the same for the same chunk."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def create_collection(client: QdrantClient, size: int, name: str = QDRANT_COLLECTION) -> None:
    """Delete the old collection (if any) and make a new, empty one."""
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
    )
    for field in FILTER_FIELDS:
        client.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)


def upload_chunks(client: QdrantClient, chunks: list[dict], vectors: np.ndarray, name: str = QDRANT_COLLECTION) -> None:
    payloads = [{k: v for k, v in chunk.items() if k != "embed_text"} for chunk in chunks]
    client.upload_points(
        collection_name=name,
        points=[
            models.PointStruct(id=point_id(chunk["chunk_id"]), vector=vector.tolist(), payload=payload)
            for chunk, vector, payload in zip(chunks, vectors, payloads)
        ],
        batch_size=256,
    )


def make_filter(law: str | None = None, lang: str | None = None, kind: str | None = None) -> models.Filter | None:
    """Only search inside one law / one language / one type, if asked."""
    conditions = [
        models.FieldCondition(key=field, match=models.MatchValue(value=value))
        for field, value in [("law", law), ("lang", lang), ("type", kind)]
        if value
    ]
    return models.Filter(must=conditions) if conditions else None


def search(
    client: QdrantClient,
    query_vector: np.ndarray,
    top_k: int = 5,
    law: str | None = None,
    lang: str | None = None,
    kind: str | None = None,
    name: str = QDRANT_COLLECTION,
) -> list[tuple[float, dict]]:
    """Return the top_k most similar chunks as (score, payload)."""
    result = client.query_points(
        collection_name=name,
        query=query_vector.tolist(),
        query_filter=make_filter(law, lang, kind),
        limit=top_k,
        with_payload=True,
    )
    return [(point.score, point.payload) for point in result.points]
