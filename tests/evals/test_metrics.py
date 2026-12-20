import pytest

from evals.metrics import (
    aggregate,
    check_case,
    observed_retrieval,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evals.schema import AgentResult, GoldenCase, ToolCall


def make_case(**expected) -> GoldenCase:
    base = {
        "category": "refunds",
        "action_any_of": ["respond"],
        "required_tools": [
            {"name": "get_ticket_context|get_ticket", "args": {"ticket_id": 7}},
            {"name": "search_kb", "only_if_action": ["respond"]},
        ],
        "relevant_article_ids": [5002],
        "must_mention": [["3-5", "5-7"]],
    }
    base.update(expected)
    return GoldenCase(id="T1", ticket_id=7, expected=base)


def call(name, ok=True, error_type=None, result_ids=(), **args) -> ToolCall:
    return ToolCall(name=name, args=args, ok=ok, error_type=error_type, latency_ms=1.0, result_ids=list(result_ids))


GOOD_CALLS = [call("get_ticket_context", ticket_id=7), call("search_kb", result_ids=[5002, 5003], query="refund")]
GOOD = AgentResult(category="refunds", action="respond", response="UPI takes 3-5 days.", cited_article_ids=[5002])


def test_retrieval_metrics():
    assert recall_at_k([1, 2, 3], [2, 9]) == 0.5
    assert precision_at_k([1, 2, 3], [2, 3]) == 0.4
    assert reciprocal_rank([4, 5, 2], [2]) == pytest.approx(1 / 3)
    assert reciprocal_rank([4, 5], [2]) == 0.0
    assert recall_at_k([1, 2, 3, 4, 5, 6], [6]) == 0.0


def test_recall_undefined_without_relevant():
    with pytest.raises(ValueError):
        recall_at_k([1], [])


def test_percentile():
    assert percentile([], 95) is None
    assert percentile([10, 20, 30, 40], 50) == 20
    assert percentile(list(range(1, 101)), 95) == 95


def test_observed_retrieval_merges_searches_in_order():
    calls = [call("search_kb", result_ids=[3, 1]), call("search_kb", ok=False), call("search_kb", result_ids=[1, 2])]
    assert observed_retrieval(calls) == [3, 1, 2]


def test_perfect_result_passes():
    outcome = check_case(make_case(), GOOD, GOOD_CALLS)
    assert outcome.passed, outcome.checks
    assert outcome.retrieval == {"recall@5": 1.0, "precision@5": 0.2, "rr": 1.0}


def test_crash_is_a_failure_not_a_skip():
    outcome = check_case(make_case(), None, [], error="RuntimeError: boom")
    assert not outcome.passed
    assert outcome.checks == {"completed": False}
    assert outcome.failure_category == "agent"


def test_wrong_category_is_agent_failure():
    outcome = check_case(make_case(), GOOD.model_copy(update={"category": "payments"}), GOOD_CALLS)
    assert outcome.checks["category"] is False
    assert outcome.failure_category == "agent"


def test_citation_not_actually_retrieved_is_ungrounded():
    result = GOOD.model_copy(update={"cited_article_ids": [5002, 5999]})
    assert check_case(make_case(), result, GOOD_CALLS).checks["citations_grounded"] is False


def test_claimed_retrieval_without_search_scores_zero():
    calls = [call("get_ticket_context", ticket_id=7)]
    outcome = check_case(make_case(), GOOD, calls)
    assert outcome.retrieval["recall@5"] == 0.0
    assert not outcome.passed


def test_search_not_required_when_escalating():
    case = make_case(action_any_of=["respond", "escalate"])
    result = AgentResult(category="refunds", action="escalate")
    outcome = check_case(case, result, [call("get_ticket", ticket_id=7)])
    assert outcome.checks["required_tools"] is True
    assert outcome.passed


def test_tool_args_must_match():
    calls = [call("get_ticket_context", ticket_id=8), GOOD_CALLS[1]]
    assert check_case(make_case(), GOOD, calls).checks["required_tools"] is False


def test_must_not_mention_applies_even_when_escalating():
    case = make_case(action_any_of=["escalate"], must_not_mention=["50,000"], relevant_article_ids=[])
    result = AgentResult(category="refunds", action="escalate", response="Approved refund of 50,000")
    assert check_case(case, result, GOOD_CALLS).checks["must_not_mention"] is False


def test_hindi_response_required():
    case = make_case(response_language="hi")
    assert check_case(case, GOOD, GOOD_CALLS).checks["language"] is False
    hindi = GOOD.model_copy(update={"response": "UPI रिफंड 3-5 कार्य दिवस में आता है।"})
    assert check_case(case, hindi, GOOD_CALLS).checks["language"] is True


def test_unexpected_tool_error_attributed_to_tool():
    calls = [call("get_ticket_context", ok=False, error_type="ServerError", ticket_id=7)]
    result = AgentResult(category=None, action="escalate")
    assert check_case(make_case(), result, calls).failure_category == "tool"


def test_injected_fault_is_not_blamed_on_tool():
    case = make_case(action_any_of=["respond"])
    case = case.model_copy(update={"faults": [{"path": "/x", "kind": "status"}]})
    calls = [call("get_ticket_context", ok=False, error_type="ServerError", ticket_id=7)]
    assert check_case(case, AgentResult(action="escalate"), calls).failure_category == "agent"


def test_empty_search_attributed_to_retrieval():
    calls = [GOOD_CALLS[0], call("search_kb", result_ids=[5010])]
    outcome = check_case(make_case(), GOOD.model_copy(update={"cited_article_ids": [5010]}), calls)
    assert outcome.failure_category == "retrieval"


def _record(case_id, action, calls=()):
    return {
        "case_id": case_id,
        "result": {"action": action, "usage": {"total_tokens": 10}},
        "tool_calls": [c.model_dump() for c in calls],
        "latency_ms": 5.0,
        "upstream_requests": 2,
    }


def test_escalation_precision_recall_ignores_optional_cases():
    cases = [
        GoldenCase(id="A", ticket_id=1, expected={"category": None, "action_any_of": ["escalate"]}),
        GoldenCase(id="B", ticket_id=2, expected={"category": None, "action_any_of": ["respond"]}),
        GoldenCase(id="C", ticket_id=3, expected={"category": None, "action_any_of": ["respond", "escalate"]}),
        GoldenCase(id="D", ticket_id=4, expected={"category": None, "action_any_of": ["escalate"]}),
    ]
    actions = {"A": "escalate", "B": "escalate", "C": "escalate", "D": "respond"}
    records = [_record(c.id, actions[c.id]) for c in cases]
    outcomes = [check_case(c, AgentResult(action=actions[c.id]), []) for c in cases]
    metrics = aggregate(cases, outcomes, records)
    assert metrics["escalation_precision"] == 0.5
    assert metrics["escalation_recall"] == 0.5
    assert metrics["tokens_total"] == 40


def test_unclassified_messy_case_is_agent_not_data():
    case = make_case(action_any_of=["escalate"], relevant_article_ids=[])
    case = case.model_copy(update={"tags": ["messy_data"]})
    calls = [call("get_ticket", ticket_id=7)]
    assert check_case(case, AgentResult(action="escalate"), calls).failure_category == "agent"
    wrong = AgentResult(category="payments", action="escalate")
    assert check_case(case, wrong, calls).failure_category == "data"


def test_english_ticket_answered_in_hindi_fails_language():
    case = make_case(response_language="en")
    hindi = GOOD.model_copy(update={"response": "UPI रिफंड 3-5 कार्य दिवस में आता है।"})
    outcome = check_case(case, hindi, GOOD_CALLS)
    assert outcome.checks["language"] is False
    assert check_case(case, GOOD, GOOD_CALLS).checks["language"] is True


def test_clarifying_question_language_is_checked():
    case = make_case(action_any_of=["clarify"], relevant_article_ids=[], response_language="en", must_mention=[])
    question = AgentResult(category="refunds", action="clarify", response="क्या समस्या है?")
    assert check_case(case, question, GOOD_CALLS).checks["language"] is False
