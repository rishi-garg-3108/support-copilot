"""Ingest the corpus: load -> chunk -> embed -> upsert into Qdrant.

Usage:  python -m kettlebrook.ingest [--recreate]
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

from . import config
from .chunking import chunk_document
from .embeddings import get_embedder
from .loaders import load_document
from .store import collection_name, ensure_collection, get_client, upsert

BATCH = 64
META_FIELDS = ["doc_id", "title", "category", "format", "access", "status", "trust", "version", "product",
               "effective_date", "valid_until", "superseded_by"]


def build_payloads() -> list[dict]:
    manifest = json.loads(config.MANIFEST_PATH.read_text())["documents"]
    payloads: list[dict] = []
    for entry in manifest:
        md = load_document(entry)
        meta = {k: entry[k] for k in META_FIELDS if k in entry}
        for ch in chunk_document(md, entry["doc_id"], entry["title"]):
            payloads.append({**meta, "section": ch.section, "chunk_index": ch.index, "text": ch.text})
    return payloads


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    args = ap.parse_args()

    t0 = time.time()
    payloads = build_payloads()
    sizes = [len(p["text"]) for p in payloads]
    print(f"chunks: {len(payloads)} from {len({p['doc_id'] for p in payloads})} documents")
    print(f"chunk chars: min {min(sizes)}  median {int(statistics.median(sizes))}  max {max(sizes)}")

    embedder = get_embedder()
    client = get_client()
    name = collection_name(embedder)
    ensure_collection(client, name, embedder.dim, recreate=args.recreate)

    for i in range(0, len(payloads), BATCH):
        batch = payloads[i : i + BATCH]
        upsert(client, name, batch, embedder.embed_documents([p["text"] for p in batch]))

    print(f"collection '{name}' now holds {client.count(name).count} points ({embedder.name}, dim {embedder.dim})")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
