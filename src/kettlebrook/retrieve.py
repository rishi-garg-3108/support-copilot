"""Dense, sparse (BM25) or hybrid retrieval with metadata filters.

Usage:  python -m kettlebrook.retrieve "how long do refunds take?"
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from . import config
from .embeddings import Embedder, get_embedder
from .rerank import Reranker, get_reranker
from .sparse import sparse_query
from .store import collection_name, get_client

CANDIDATES = 20  # how many results each search contributes before they are merged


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
    mode: str = "hybrid",  # "dense", "sparse" or "hybrid"
    rerank: bool = False,
    reranker: Reranker | None = None,
    embedder: Embedder | None = None,
    client: QdrantClient | None = None,
) -> list[Hit]:
    embedder = embedder or get_embedder()
    client = client or get_client()
    name = collection_name(embedder)
    query_filter = build_filter(only_current, access)
    # With reranking, fetch a wider pool first, then keep the best k after re-ordering.
    limit = max(k, config.RERANK_CANDIDATES) if rerank else k

    if mode == "dense":
        res = client.query_points(
            name, query=embedder.embed_query(query), using="dense",
            query_filter=query_filter, limit=limit, with_payload=True,
        )
    elif mode == "sparse":
        res = client.query_points(
            name, query=sparse_query(query), using="sparse",
            query_filter=query_filter, limit=limit, with_payload=True,
        )
    elif mode == "hybrid":
        # Run both searches, then merge by rank (Reciprocal Rank Fusion).
        # The filter goes on each search, so excluded documents never become candidates.
        res = client.query_points(
            name,
            prefetch=[
                models.Prefetch(
                    query=embedder.embed_query(query), using="dense", filter=query_filter, limit=CANDIDATES
                ),
                models.Prefetch(query=sparse_query(query), using="sparse", filter=query_filter, limit=CANDIDATES),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
    else:
        raise ValueError(f"unknown search mode: {mode}")
    hits = [
        Hit(p.payload["doc_id"], p.payload["title"], p.payload["section"], p.payload["text"], p.score, p.payload)
        for p in res.points
    ]
    if rerank and hits:
        reranker = reranker or get_reranker()
        for hit, score in zip(hits, reranker.scores(query, [h.text for h in hits])):
            hit.score = score
        hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:k]


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "how long do refunds take?"
    for rank, h in enumerate(search(q, rerank=True), 1):
        print(f"{rank}. [{h.score:.3f}] {h.doc_id} > {h.section or '-'}")
