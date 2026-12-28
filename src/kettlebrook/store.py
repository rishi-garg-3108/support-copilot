"""Qdrant helpers: client, collection setup, idempotent upsert."""
from __future__ import annotations

import uuid

from qdrant_client import QdrantClient, models

from . import config
from .sparse import sparse_document

_NAMESPACE = uuid.UUID("6f1c0b0e-4c53-4b9e-9d0a-5a1f3b7c2d11")
KEYWORD_FIELDS = ["doc_id", "status", "access", "category", "trust"]


def get_client() -> QdrantClient:
    if config.QDRANT_URL:
        return QdrantClient(url=config.QDRANT_URL)
    return QdrantClient(path=config.QDRANT_PATH)


def collection_name(embedder) -> str:
    """One collection per embedding model, so you can compare models side by side."""
    return f"{config.COLLECTION_PREFIX}__{config.slug(embedder.name)}"


def ensure_collection(client: QdrantClient, name: str, dim: int, recreate: bool = False) -> None:
    exists = client.collection_exists(name)
    if exists and recreate:
        client.delete_collection(name)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=name,
            # two vectors per chunk: "dense" for meaning, "sparse" for exact words
            vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
    if config.QDRANT_URL:  # payload indexes only have an effect on a real server
        for field in KEYWORD_FIELDS:
            client.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)


def point_id(doc_id: str, chunk_index: int) -> str:
    """Deterministic id: re-running ingestion overwrites the same points instead of creating duplicates."""
    return str(uuid.uuid5(_NAMESPACE, f"{doc_id}:{chunk_index}"))


def upsert(client: QdrantClient, name: str, payloads: list[dict], vectors: list[list[float]]) -> None:
    points = [
        models.PointStruct(
            id=point_id(p["doc_id"], p["chunk_index"]),
            vector={"dense": v, "sparse": sparse_document(p["text"])},
            payload=p,
        )
        for p, v in zip(payloads, vectors)
    ]
    client.upsert(collection_name=name, points=points)
