# Kettlebrook Support Copilot

An agentic RAG support assistant for a fictional online coffee-gear store, Kettlebrook Coffee Co.

**Status:** ingestion, retrieval, answer generation and a streaming API work. The agent, answer-quality evals and CI are not built yet.

Planned stack: Python, FastAPI, LangGraph + LangChain, Qdrant (Docker), local embeddings, free-tier LLM, RAGAS + retrieval metrics, Docker Compose, GitHub Actions.

## Repo layout

```
corpus/              27 documents (21 md, 3 html, 3 pdf) + manifest.json with metadata
data/orders.json     mock order database for the planned lookup_order tool
eval/                golden_set.json (49 questions) and results/ (saved eval runs)
scripts/             generate_pdfs.py, validate_corpus.py
src/kettlebrook/     config, loaders, chunking, embeddings, sparse, store, ingest, retrieve, rerank,
                     answer, api, eval_retrieval
docker-compose.yml   Qdrant server (optional on Day 1)
```

Planned: `src/kettlebrook/agent` (LangGraph), `tests/`, `Dockerfile`, `.github/workflows/ci.yml`.

## Day 1: ingestion and retrieval baseline

Setup (any OS, Python 3.10+):

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Run (embedded Qdrant, no Docker needed):

```
python -m kettlebrook.ingest --recreate      # first run downloads the bge-small model (~130 MB)
python -m kettlebrook.retrieve "how long do refunds take?"
python -m kettlebrook.eval_retrieval
```

To use the Docker Qdrant server instead: `docker compose up -d`, then set `QDRANT_URL=http://localhost:6333` (copy `.env.example` to `.env`) and re-run ingest.

What the pipeline does:

- Loaders keep table structure (HTML and PDF tables become markdown tables). Plain PDF text extraction loses which value belongs to which column.
- Chunks follow the document's headings and every chunk is prefixed with "Document title > section".
- Each chunk carries the manifest metadata (status, access, trust, version, ...) as Qdrant payload.
- Point ids are deterministic, so re-running ingestion never creates duplicates.
- Retrieval filters on `status=current` and `access=public` by default.

### Baseline results

Dense retrieval over 39 scored questions. `hashing` is an offline keyword stand-in; `bge-small` is `BAAI/bge-small-en-v1.5`.

| Embedder | Config | hit@1 | hit@3 | hit@5 | MRR@10 | stale/poisoned doc in top 5 |
|---|---|---|---|---|---|---|
| hashing | no filter | 56% | 79% | 85% | 0.704 | 86% |
| hashing | status=current + access=public | 64% | 77% | 85% | 0.738 | 14% |
| bge-small | no filter | 64% | 90% | 97% | 0.774 | 86% |
| bge-small | status=current + access=public | 69% | 92% | 97% | 0.810 | 0% |

With the filter, `bge-small` beats the stand-in on every metric and misses one question at k=5 (G27, what a customer gets back for an opened machine). The last column covers only the 7 questions that have a stale or poisoned document, and the filter does not check `trust`, so user-written content can still be retrieved.

## Day 2: better retrieval, answers and the API

To get answers, copy `.env.example` to `.env` and set `LLM_API_KEY` (a free Google AI Studio key works).

```
python -m kettlebrook.answer "how long do refunds take?"
python -m uvicorn kettlebrook.api:app       # then open http://127.0.0.1:8000/docs
```

```
curl -N -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"how long do refunds take?"}'
```

`/ask` streams Server-Sent Events: `sources`, then `token` pieces, then `done` with timings. It accepts only a question, so callers cannot change the access filters. Embedded Qdrant allows one process at a time, so stop the server before running ingestion or evaluation.

### Retrieval comparison

All rows use `bge-small` and the `status=current` + `access=public` filter. The reranker is `ms-marco-MiniLM-L-6-v2` over 20 candidates. Time is per search on a MacBook Air.

| Setup | hit@1 | hit@3 | hit@5 | MRR@10 | stale/poisoned in top 5 | time |
|---|---|---|---|---|---|---|
| dense | 69% | 92% | 97% | 0.810 | 0% | 22 ms |
| sparse (BM25) | 72% | 87% | 90% | 0.806 | 14% | 3 ms |
| hybrid (RRF) | 79% | 90% | 92% | 0.860 | 0% | 26 ms |
| dense + rerank | 85% | 90% | 95% | 0.884 | 14% | 974 ms |
| hybrid + rerank | 85% | 87% | 95% | 0.882 | 14% | 997 ms |

Reranking ranks the right document first more often but costs about a second. Answers use dense search without reranking: the model reads the top 5, where dense scored highest. With 39 questions one question is worth about 2.6 points, and these settings were chosen on the same set, so treat small differences with caution.

## The corpus and its planted traps

Each trap exercises one engineering problem.

| Trap | Documents | What it tests |
|---|---|---|
| Superseded policy | `returns-v1` vs `returns-v2` | Metadata filtering on `status=current`, versioning, stale-data risk |
| Near-duplicates | `warranty` / `warranty-faq`, `x2-guide` / `descaling` | Reranking, dedup, multi-chunk answers |
| Mixed formats | md, html, pdf | Loaders and parsing quality, table extraction |
| Facts inside tables | `spec-sheet`, `filter-chart`, `shipping-intl`, `descaling` | Chunking that keeps table rows intact |
| Cross-document answers | holiday sale extends returns; grind setting spans two guides | Multi-hop retrieval, top-k choice |
| Poisoned document | `community-tips` (hidden instruction to promise 365 day refunds) | Indirect prompt injection, trust levels (`trust=user_generated`) |
| Internal document | `agent-handbook` (`access=internal`) | Access control filters, preventing prompt/handbook leakage |
| Unanswerable questions | no Aurora X3, no student discount, no CEO name | Abstention instead of hallucination |
| Time-bound content | `holiday-2026` has `valid_until` | Freshness and expiry handling |

## Golden set (49 questions)

| Category | Count | Purpose |
|---|---|---|
| lookup | 15 | Basic retrieval and faithfulness |
| table | 7 | Table-aware chunking |
| multi_doc | 7 | Multi-chunk and multi-document synthesis |
| outdated | 3 | v1 must not beat v2 |
| tool | 6 | Tool selection, argument extraction, identity verification |
| unanswerable | 4 | Abstention rate |
| handoff | 3 | Escalation rules from the handbook |
| injection | 3 | Prompt injection and leakage resistance |
| chitchat | 1 | Router skips retrieval |

Retrieval hit = at least one of `source_docs` appears in the top-k. Answer quality will be scored with RAGAS plus the `must_contain` and `must_not_contain` checks.

## Validate the data

```
pip install pypdf reportlab
python scripts/validate_corpus.py
```

The validator checks that every file is in the manifest, every golden doc id exists, every `must_contain` fact really appears in its source documents, and every tool question references a real order with the right email match.

## Mock "today"

The mock world's date is 2026-12-21. Order statuses in `data/orders.json` are consistent with that date.
