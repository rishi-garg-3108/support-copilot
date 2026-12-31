"""Central configuration. Everything can be overridden with environment variables."""
import os
import re
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
CORPUS_DIR = ROOT / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
ORDERS_PATH = ROOT / "data" / "orders.json"  # mock order database
TICKETS_PATH = Path(os.getenv("TICKETS_PATH", str(ROOT / "data" / "tickets.jsonl")))  # mock help desk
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

# Answering: any OpenAI-compatible API. The default is Google Gemini's free tier.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_API_KEY = os.getenv("LLM_API_KEY")

# What the LLM gets to read. Dense search had the best hit@5 in the evaluation.
SEARCH_MODE = os.getenv("SEARCH_MODE", "dense")
RERANK = os.getenv("RERANK", "false").lower() == "true"
TOP_K = int(os.getenv("TOP_K", "5"))

# The mock world's date: order data and sale deadlines are written around it
TODAY = os.getenv("TODAY", "2026-12-21")

# Agent: how many times it may rewrite a query and search again. The cap is what stops it looping.
MAX_REWRITES = int(os.getenv("MAX_REWRITES", "1"))

# Send the whole policy to the model when any part of it matches
EXPAND_POLICIES = os.getenv("EXPAND_POLICIES", "true").lower() == "true"

# Chunking
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
