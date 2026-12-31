"""Routing tests. A fake model and a fake search are used, so no API key or downloads are needed."""
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from kettlebrook.agent.graph import build_graph, merge_hits, parse_grade, parse_route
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
    state, searched = run(["docs", "yes", "5-7 business days [1]."], "How long do refunds take?")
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


def test_weak_results_are_searched_again_with_a_new_query():
    state, searched = run(["docs", "no", "refund processing time", "yes", "answer"], "Where's my money?")
    assert searched == ["Where's my money?", "refund processing time"]
    assert state["rewrites"] == 1
    assert state["answer"] == "answer"


def test_retry_cap_stops_the_loop():
    # the grader never says yes, yet the agent must still finish
    state, searched = run(["docs", "no", "ceo name", "no", "I don't know."], "Who is the CEO?")
    assert len(searched) == 2
    assert state["answer"] == "I don't know."


def test_only_a_clear_no_triggers_a_retry():
    assert parse_grade("No.") is False
    assert parse_grade("yes") is True
    assert parse_grade("not sure") is True


def test_merge_keeps_both_searches_without_repeats():
    other = Hit("shipping", "Shipping", "Rates", "Express is $14.95.", 0.5, {})
    assert merge_hits([HIT], [other, HIT]) == [HIT, other]
