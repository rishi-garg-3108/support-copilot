"""The agent graph.

    router ── docs ──────> search ──> respond ──> end
       └───── chitchat ──> small_talk ──────────> end

Each node reads the shared state and returns only the keys it changes.
The model and the search function are passed in, so tests can replace them with fakes.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from ..answer import build_messages
from ..retrieve import Hit

ROUTER_PROMPT = """Classify the customer's message. Reply with one word only.

chitchat - only a greeting, thanks or goodbye, with no question, problem or request in it
docs     - anything else

If you are unsure, reply docs."""

SMALL_TALK_PROMPT = """You are the customer support assistant for Kettlebrook Coffee Co.
Reply to the customer's greeting or thanks in one or two friendly sentences and offer help.
Do not state any policy, price or fact about the company."""


class AgentState(TypedDict, total=False):
    question: str
    route: Literal["docs", "chitchat"]
    hits: list[Hit]
    answer: str


def parse_route(reply: str) -> Literal["docs", "chitchat"]:
    """Anything unclear goes to search: a needless search costs less than a missed question."""
    words = reply.strip().lower().split()
    return "chitchat" if words and words[0].strip(".,!\"'*`") == "chitchat" else "docs"


def build_graph(llm, retriever: Callable[[str], list[Hit]]):
    def router(state: AgentState) -> AgentState:
        reply = llm.invoke([("system", ROUTER_PROMPT), ("human", state["question"])])
        return {"route": parse_route(str(reply.text))}

    def search(state: AgentState) -> AgentState:
        return {"hits": retriever(state["question"])}

    def respond(state: AgentState) -> AgentState:
        reply = llm.invoke(build_messages(state["question"], state["hits"]))
        return {"answer": str(reply.text)}

    def small_talk(state: AgentState) -> AgentState:
        reply = llm.invoke([("system", SMALL_TALK_PROMPT), ("human", state["question"])])
        return {"hits": [], "answer": str(reply.text)}

    graph = StateGraph(AgentState)
    graph.add_node("router", router)
    graph.add_node("search", search)
    graph.add_node("respond", respond)
    graph.add_node("small_talk", small_talk)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", lambda state: state["route"], {"docs": "search", "chitchat": "small_talk"})
    graph.add_edge("search", "respond")
    graph.add_edge("respond", END)
    graph.add_edge("small_talk", END)
    return graph.compile()
