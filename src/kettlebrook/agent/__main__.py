"""Run the agent from the command line and show which path it took.

Usage:  python -m kettlebrook.agent "how long do refunds take?"
"""
from __future__ import annotations

import sys

from ..answer import get_llm, retrieve_for_answer
from .graph import build_graph


def main() -> None:
    question = " ".join(sys.argv[1:]) or "how long do refunds take?"
    agent = build_graph(get_llm(), retrieve_for_answer)

    path: list[str] = []
    state: dict = {}
    # "updates" mode yields what each node returned, one node at a time
    for update in agent.stream({"question": question}, stream_mode="updates"):
        for node, changes in update.items():
            path.append(node)
            state.update(changes)

    print("path:", " -> ".join(path))
    print()
    print(state["answer"])
    if state["hits"]:
        print("\nSources:")
        for number, hit in enumerate(state["hits"], 1):
            print(f"  [{number}] {hit.doc_id} > {hit.section or '-'}")


if __name__ == "__main__":
    main()
