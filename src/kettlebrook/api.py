"""HTTP API for the support assistant.

Run:   uvicorn kettlebrook.api:app
Docs:  http://127.0.0.1:8000/docs

POST /ask streams Server-Sent Events: "sources" first, then many "token" events, then "done".
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from . import config
from .answer import get_llm, retrieve_for_answer, stream_answer
from .embeddings import get_embedder
from .rerank import get_reranker
from .store import collection_name, get_client

log = logging.getLogger("uvicorn.error")


class AskRequest(BaseModel):
    # Only the question is accepted. A caller must not be able to change the access or status filters.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the models and open the database once, at startup, not on every request
    app.state.llm = get_llm()
    app.state.embedder = get_embedder()
    app.state.client = get_client()
    app.state.reranker = get_reranker() if config.RERANK else None
    # embedded Qdrant and the local models are not built for parallel use, so searches take turns
    app.state.search_lock = threading.Lock()
    name = collection_name(app.state.embedder)
    if not app.state.client.collection_exists(name):
        raise RuntimeError(f"Collection '{name}' not found. Run: python -m kettlebrook.ingest --recreate")
    yield
    app.state.client.close()


app = FastAPI(title="Kettlebrook Support Copilot", lifespan=lifespan)


def event(name: str, data: dict) -> str:
    """One Server-Sent Event. JSON keeps newlines in the text from breaking the format."""
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> StreamingResponse:
    state = request.app.state
    started = time.perf_counter()

    def elapsed_ms() -> int:
        return round(1000 * (time.perf_counter() - started))

    # Search before the response starts, so a search failure is a normal HTTP 500
    with state.search_lock:
        hits = retrieve_for_answer(body.question, embedder=state.embedder, client=state.client, reranker=state.reranker)
    retrieval_ms = elapsed_ms()

    def events() -> Iterator[str]:
        sources = [
            {"id": n, "doc_id": h.doc_id, "title": h.title, "section": h.section} for n, h in enumerate(hits, 1)
        ]
        yield event("sources", {"sources": sources})
        first_token_ms = None
        try:
            for piece in stream_answer(body.question, hits, state.llm):
                if first_token_ms is None:
                    first_token_ms = elapsed_ms()
                yield event("token", {"text": piece})
        except Exception:
            # The status code is already sent, so report the failure as an event and keep details in the log
            log.exception("answer generation failed")
            yield event("error", {"message": "Sorry, I couldn't generate an answer. Please try again."})
            return
        timings = {"retrieval_ms": retrieval_ms, "first_token_ms": first_token_ms, "total_ms": elapsed_ms()}
        log.info("ask timings: %s", timings)
        yield event("done", timings)

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
