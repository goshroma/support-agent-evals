import pytest

from agent.graph import run_agent
from agent.language import reply_matches, script_of, ticket_script
from agent.llm import ScriptedLLM
from agent.state import Clarification, Reply
from tests.agent.test_graph import classification, tools  # noqa: F401

HINDI = "आपका रिफंड 5-7 कार्य दिवस में आएगा।"
ENGLISH = "Upload proof of delivery within 7 days."


def sequence(*items):
    queue = list(items)

    def next_item(user):
        return queue.pop(0)

    return next_item


def model(replies, clarify=None, classify=None):
    responses = {
        "Classification": lambda user: classify or classification(),
        "Reply": sequence(*[Reply(answerable=True, response=r, cited_article_ids=[5006]) for r in replies]),
    }
    if clarify:
        responses["Clarification"] = sequence(*[Clarification(question=q) for q in clarify])
    return ScriptedLLM(responses)


def test_script_detection():
    assert script_of("Refund kab tak aayega?") == "latin"
    assert script_of("रिफंड की स्थिति बताएं order_H12") == "devanagari"
    assert script_of("") == "latin"
    assert ticket_script({"ticket": {"subject": "रिफंड", "description": ""}}) == "devanagari"
    assert not reply_matches("ठीक है, ARN 123", "latin")
    assert reply_matches(HINDI, "devanagari")


async def test_wrong_script_is_repaired(tools):  # noqa: F811
    llm = model([HINDI, ENGLISH])
    result, state = await run_agent({"ticket_id": 109}, tools, llm, retry_delay_s=0)
    assert result.action == "respond" and result.response == ENGLISH
    assert state["trace"][-2:] == ["respond:repair", "respond:ok"]
    assert "Do not use Devanagari" in llm.systems[2]
    assert result.usage["output_tokens"] == 60


async def test_persistent_wrong_script_escalates(tools):  # noqa: F811
    result, state = await run_agent({"ticket_id": 109}, tools, model([HINDI, HINDI]), retry_delay_s=0)
    assert result.action == "escalate"
    assert "customer's script (latin)" in result.escalation_reason
    assert state["trace"][-3:] == ["respond:repair", "respond:wrong_language", "fallback"]


async def test_hindi_ticket_needs_devanagari_reply(tools):  # noqa: F811
    llm = model([ENGLISH, HINDI], classify=classification(category="refunds").model_copy(update={"language": "hi"}))
    result, _ = await run_agent({"ticket_id": 133}, tools, llm, retry_delay_s=0)
    assert result.response == HINDI


async def test_guard_can_be_disabled(tools):  # noqa: F811
    llm = model([HINDI])
    from agent.graph import build_graph

    graph = build_graph(llm, tools, retry_delay_s=0, language_guard=False)
    state = await graph.ainvoke({"ticket_id": 109, "usage": {}, "trace": []})
    assert state["response"] == HINDI and state["trace"][-1] == "respond:ok"


async def test_correct_script_costs_one_call(tools):  # noqa: F811
    llm = model([ENGLISH])
    await run_agent({"ticket_id": 109}, tools, llm, retry_delay_s=0)
    assert [n for n, _ in llm.calls] == ["Classification", "Reply"]


@pytest.mark.parametrize(
    "questions, expected, trace",
    [
        (["क्या समस्या है?", "What exactly is failing?"], "What exactly is failing?", ["clarify:repair", "clarify"]),
        (["क्या समस्या है?", "कब से?"], "Could you share what is failing", ["clarify:fixed_question"]),
    ],
)
async def test_clarify_language_guard(tools, questions, expected, trace):  # noqa: F811
    llm = model([], clarify=questions, classify=classification(action="clarify", category="other"))
    result, state = await run_agent({"ticket_id": 127}, tools, llm, retry_delay_s=0)
    assert result.action == "clarify"
    assert result.response.startswith(expected)
    assert state["trace"][-len(trace) :] == trace
