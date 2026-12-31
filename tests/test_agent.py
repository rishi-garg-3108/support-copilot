"""Routing tests. A fake model and a fake search are used, so no API key or downloads are needed."""
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from kettlebrook.agent.graph import build_graph, parse_route
from kettlebrook.retrieve import Hit

HIT = Hit("returns-v2", "Returns", "Refunds", "Refunds take 5-7 business days.", 1.0, {"trust": "official"})


def run(replies: list[str], question: str):
    searched: list[str] = []

    def fake_search(query: str) -> list[Hit]:
        searched.append(query)
        return [HIT]

    agent = build_graph(FakeListChatModel(responses=replies), fake_search)
    return agent.invoke({"question": question}), searched


def test_question_is_searched_then_answered():
    state, searched = run(["docs", "5-7 business days [1]."], "How long do refunds take?")
    assert searched == ["How long do refunds take?"]
    assert state["answer"] == "5-7 business days [1]."


def test_small_talk_skips_search():
    state, searched = run(["chitchat", "You're welcome!"], "Thanks!")
    assert searched == []
    assert state["answer"] == "You're welcome!"


def test_unclear_route_falls_back_to_search():
    assert parse_route("Chitchat.") == "chitchat"
    assert parse_route("I think this is chitchat") == "docs"
    assert parse_route("") == "docs"
