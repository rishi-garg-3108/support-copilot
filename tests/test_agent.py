"""Routing tests. A fake model and a fake search are used, so no API key or downloads are needed."""
from langchain_core.language_models.fake_chat_models import FakeListChatModel, FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from kettlebrook.agent.graph import NOT_VERIFIED, build_graph, merge_hits, parse_grade, parse_route
from kettlebrook.agent.tools import lookup_order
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


class FakeToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def run_order(question: str, order_id: str, email: str):
    """The fake model routes to "order", asks for the tool with these arguments, then answers."""
    searched: list[str] = []

    def fake_search(query: str) -> list[Hit]:
        searched.append(query)
        return [HIT]

    call = {"name": "lookup_order", "args": {"order_id": order_id, "email": email}, "id": "1"}
    model = FakeToolModel(
        responses=[AIMessage("order"), AIMessage("", tool_calls=[call]), AIMessage("It is on the way.")]
    )
    return build_graph(model, fake_search).invoke({"question": question}), searched


def test_verified_order_is_given_to_the_answer_step():
    state, searched = run_order("Where is KB-10002? bob@example.com", "KB-10002", "bob@example.com")
    assert state["order"]["status"] == "in_transit"
    assert "customer_email" not in state["order"]
    assert state["answer"] == "It is on the way."


def test_wrong_email_reveals_nothing():
    state, searched = run_order("Where is KB-10002? eve@example.com", "KB-10002", "eve@example.com")
    assert state["answer"] == NOT_VERIFIED
    assert "order" not in state
    assert searched == []


def test_email_the_customer_never_typed_is_not_used():
    # the model invents the right email; the lookup must still not happen
    state, _ = run_order("Where is KB-10002?", "KB-10002", "bob@example.com")
    assert state["lookup"] == "missing"
    assert "order" not in state


def test_unknown_order_and_wrong_email_look_the_same():
    assert lookup_order("KB-99999", "bob@example.com") is None
    assert lookup_order("KB-10002", "eve@example.com") is None
    assert lookup_order("kb-10002", "BOB@example.com")["order_id"] == "KB-10002"
