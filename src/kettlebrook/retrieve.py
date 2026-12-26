"""Retrieval with metadata filters.

Usage:  python -m kettlebrook.retrieve "how long do refunds take?"
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from .embeddings import Embedder, get_embedder
from .store import collection_name, get_client


@dataclass
class Hit:
    doc_id: str
    title: str
    section: str
    text: str
    score: float
    payload: dict


def build_filter(only_current: bool = True, access: str | None = "public") -> models.Filter | None:
    """Default customer-facing filter: only current documents that are safe to show customers."""
    must = []
    if only_current:
        must.append(models.FieldCondition(key="status", match=models.MatchValue(value="current")))
    if access:
        must.append(models.FieldCondition(key="access", match=models.MatchValue(value=access)))
    return models.Filter(must=must) if must else None


def search(
    query: str,
    k: int = 5,
    *,
    only_current: bool = True,
    access: str | None = "public",
    embedder: Embedder | None = None,
    client: QdrantClient | None = None,
) -> list[Hit]:
    embedder = embedder or get_embedder()
    client = client or get_client()
    res = client.query_points(
        collection_name=collection_name(embedder),
        query=embedder.embed_query(query),
        query_filter=build_filter(only_current, access),
        limit=k,
        with_payload=True,
    )
    return [
        Hit(p.payload["doc_id"], p.payload["title"], p.payload["section"], p.payload["text"], p.score, p.payload)
        for p in res.points
    ]


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "how long do refunds take?"
    for rank, h in enumerate(search(q), 1):
        print(f"{rank}. [{h.score:.3f}] {h.doc_id} > {h.section or '-'}")
