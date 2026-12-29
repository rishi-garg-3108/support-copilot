"""Central configuration. Everything can be overridden with environment variables."""
import os
import re
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
CORPUS_DIR = ROOT / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
GOLDEN_PATH = ROOT / "eval" / "golden_set.json"
RESULTS_DIR = ROOT / "eval" / "results"

# Vector DB: set QDRANT_URL (e.g. http://localhost:6333) to use the Docker server.
# If it is not set, Qdrant runs embedded and stores data in QDRANT_PATH (no Docker needed).
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_PATH = os.getenv("QDRANT_PATH", str(ROOT / ".qdrant"))
COLLECTION_PREFIX = os.getenv("QDRANT_COLLECTION", "kettlebrook")

# Embeddings: "fastembed" (real model, needs internet once to download) or
# "hashing" (offline keyword stand-in, used to test the pipeline without a model download).
EMBEDDER = os.getenv("EMBEDDER", "fastembed")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Reranking: a cross-encoder re-orders the best candidates (about 80 MB, downloaded on first use)
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))

# Chunking
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
