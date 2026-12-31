"""Run the agent from the command line and show which path it took.

Usage:  python -m kettlebrook.agent "how long do refunds take?"
"""
from __future__ import annotations

import sys
from functools import lru_cache

from ..answer import get_llm, retrieve_for_answer
from ..embeddings import get_embedder
from ..store import get_client
from .graph import build_graph


@lru_cache(maxsize=1)
def search_resources():
    """Loaded on the first search, then reused: a retry must not open the database twice."""
    return get_embedder(), get_client()


def retriever(query: str):
    embedder, client = search_resources()
    return retrieve_for_answer(query, embedder=embedder, client=client)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "how long do refunds take?"
    agent = build_graph(get_llm(), retriever)

    path: list[str] = []
    state: dict = {}
    # "updates" mode yields what each node returned, one node at a time
    for update in agent.stream({"question": question}, stream_mode="updates"):
        for node, changes in update.items():
            path.append(node)
            state.update(changes)
            if node == "grade":
                print(f"grade: {'enough to answer' if changes['relevant'] else 'weak'}")
            elif node == "order_lookup":
                print(f"order lookup: {changes['lookup'].replace('_', ' ')}")
            if "ticket" in changes:
                print(f"ticket: {changes['ticket']['id']} ({changes['ticket']['priority']})")
            if node == "rewrite":
                print(f"new search query: {changes['query']}")

    print("path:", " -> ".join(path))
    print()
    print(state["answer"])
    if state["hits"]:
        print("\nSources:")
        for number, hit in enumerate(state["hits"], 1):
            print(f"  [{number}] {hit.doc_id} > {hit.section or '-'}")

    if search_resources.cache_info().currsize:  # close the database if a search opened it
        search_resources()[1].close()


if __name__ == "__main__":
    main()
