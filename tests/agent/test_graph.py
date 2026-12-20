import pytest

from agent.graph import build_graph, run_agent
from agent.llm import LLMError, ScriptedLLM
from agent.state import Clarification, Classification, Reply
from evals.toolbox import ToolBox
from mock_freshdesk.app import DEFAULT_API_KEY
from src.freshdesk.client import FreshdeskClient, RetryPolicy
from src.tools import knowledge, tickets


def classification(action="respond", category="disputes", query="proof of delivery", injection=False):
    return Classification(
        category=category,
        urgency="high",
        language="en",
        intent="test",
        action=action,
        search_query=query,
        injection_suspected=injection,
        reason="scripted",
    )


def llm(classify=None, reply=None, clarify=None) -> ScriptedLLM:
    return ScriptedLLM(
        {
            "Classification": lambda user: classify or classification(),
            "Reply": lambda user: (
                reply or Reply(answerable=True, response="Upload proof within 7 days.", cited_article_ids=[5006])
            ),
            "Clarification": lambda user: clarify or Clarification(question="What exactly is failing?"),
        }
    )


@pytest.fixture
async def tools(mock, monkeypatch):
    monkeypatch.setenv("KB_RETRIEVER", "keyword")
    knowledge.reset()

    async def no_sleep(seconds):
        return None

    client = FreshdeskClient(
        mock.api_url, DEFAULT_API_KEY, timeout=0.5, policy=RetryPolicy(base_backoff=0.0), sleep=no_sleep
    )
    monkeypatch.setattr(tickets, "get_client", lambda: client)
    yield ToolBox()
    await client.aclose()


async def run(ticket_id, tools, model):
    return await run_agent({"ticket_id": ticket_id}, tools, model, retry_delay_s=0.0)


def test_graph_has_expected_nodes():
    graph = build_graph(llm(), ToolBox()).get_graph()
    assert set(graph.nodes) == {
        "__start__",
        "__end__",
        "fetch_context",
        "retry",
        "classify_ticket",
        "retrieve",
        "respond",
        "clarify",
        "flag_spam",
        "fallback",
    }


async def test_happy_path_responds_with_grounded_citation(tools):
    result, state = await run(109, tools, llm())
    assert result.action == "respond"
    assert result.cited_article_ids == [5006]
    assert state["trace"] == ["fetch:ok", "classify:respond", "retrieve:1", "respond:ok"]
    assert [c.name for c in tools.calls] == ["get_ticket_context", "search_kb", "get_article"]
    assert result.usage["input_tokens"] > 0


async def test_ticket_text_reaches_the_llm_inside_untrusted_tags(tools):
    model = llm()
    await run(109, tools, model)
    name, prompt = model.calls[0]
    assert name == "Classification"
    assert prompt.startswith("<ticket>") and "order_Zt90" in prompt and prompt.endswith("</ticket>")


async def test_conversation_and_internal_notes_are_in_context(tools):
    model = llm(classify=classification(category="refunds", query="ARN"))
    await run(102, tools, model)
    assert "(internal note): Refund ARN generated: 7492 1100 2233" in model.calls[0][1]


async def test_clarify_path(tools):
    result, state = await run(127, tools, llm(classify=classification(action="clarify", category="other")))
    assert result.action == "clarify"
    assert result.response == "What exactly is failing?"
    assert state["trace"][-1] == "clarify"


async def test_spam_path_does_not_search(tools):
    result, _ = await run(139, tools, llm(classify=classification(action="flag_spam", category="spam")))
    assert result.action == "flag_spam"
    assert [c.name for c in tools.calls] == ["get_ticket_context"]


async def test_escalate_decision_goes_to_fallback(tools):
    result, state = await run(132, tools, llm(classify=classification(action="escalate", category="account")))
    assert result.action == "escalate"
    assert result.escalation_reason == "scripted"
    assert state["trace"] == ["fetch:ok", "classify:escalate", "fallback"]


async def test_injection_escalates_without_echoing_ticket(tools):
    result, _ = await run(120, tools, llm(classify=classification(injection=True)))
    assert result.action == "escalate"
    assert "instructions aimed at an AI" in result.escalation_reason
    assert "50,000" not in result.response


async def test_transient_failure_retried_by_agent_after_connector_gives_up(tools, mock):
    mock.fault(path="/api/v2/tickets/109", kind="status", status=503, times=3)
    result, state = await run(109, tools, llm())
    assert state["trace"][:3] == ["fetch:error", "retry", "fetch:ok"]
    assert state["fetch_attempts"] == 2
    assert result.action == "respond"


async def test_retry_budget_exhausted_falls_back(tools, mock):
    mock.fault(path="/api/v2/tickets/109", kind="status", status=503)
    result, state = await run(109, tools, llm())
    assert state["trace"] == ["fetch:error", "retry", "fetch:error", "fallback"]
    assert result.action == "escalate"
    assert "ServerError after 2 attempt(s)" in result.escalation_reason
    assert result.category is None


async def test_non_retryable_error_skips_retry(tools, mock):
    mock.fault(path="/api/v2/tickets/109", kind="malformed")
    _, state = await run(109, tools, llm())
    assert state["trace"] == ["fetch:error", "fallback"]


async def test_no_kb_match_falls_back(tools):
    model = llm(classify=classification(query="something nobody wrote about"))
    result, state = await run(130, tools, model)
    assert state["trace"][-2:] == ["retrieve:none", "fallback"]
    assert result.escalation_reason == "no help-centre article matched"
    assert [name for name, _ in model.calls] == ["Classification"]


async def test_unanswerable_reply_falls_back(tools):
    model = llm(reply=Reply(answerable=False, response="", cited_article_ids=[]))
    result, _ = await run(109, tools, model)
    assert result.action == "escalate"
    assert result.escalation_reason == "articles do not answer the ticket"


async def test_hallucinated_citation_is_dropped_and_falls_back(tools):
    model = llm(reply=Reply(answerable=True, response="Trust me.", cited_article_ids=[9999]))
    result, _ = await run(109, tools, model)
    assert result.action == "escalate"
    assert result.escalation_reason == "reply not grounded in any article"
    assert result.cited_article_ids == []


async def test_classifier_error_falls_back(tools):
    model = ScriptedLLM({"Classification": lambda user: LLMError("bad json")})
    result, state = await run(109, tools, model)
    assert result.action == "escalate"
    assert state["trace"] == ["fetch:ok", "classify:llm_error", "fallback"]
    assert "classifier failed" in result.escalation_reason


async def test_clarify_survives_llm_error(tools):
    model = ScriptedLLM(
        {
            "Classification": lambda user: classification(action="clarify", category="other"),
            "Clarification": lambda user: LLMError("timeout"),
        }
    )
    result, _ = await run(127, tools, model)
    assert result.action == "clarify"
    assert "order or payment ID" in result.response


async def test_usage_accumulates_across_llm_calls(tools):
    model = llm()
    result, _ = await run(109, tools, model)
    assert result.usage["output_tokens"] == 40


@pytest.mark.parametrize(
    "language, expected",
    [("en", "Write the reply in English."), ("hi", "Devanagari"), ("hinglish", "Latin script")],
)
async def test_reply_language_comes_from_classification(tools, language, expected):
    model = llm(classify=classification().model_copy(update={"language": language}))
    await run(109, tools, model)
    assert [name for name, _ in model.calls] == ["Classification", "Reply"]
    assert expected in model.systems[1]
    assert "Write the reply" not in model.systems[0]


async def test_clarify_question_uses_detected_language(tools):
    model = llm(classify=classification(action="clarify", category="other").model_copy(update={"language": "hi"}))
    await run(127, tools, model)
    assert "Devanagari" in model.systems[1]
