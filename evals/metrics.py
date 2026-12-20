import math
import re
from dataclasses import dataclass, field

from evals.schema import AgentResult, GoldenCase, ToolCall

K = 5
DEVANAGARI = re.compile(r"[\u0900-\u097F]")


@dataclass
class CaseOutcome:
    case_id: str
    passed: bool
    checks: dict[str, bool]
    failure_category: str | None
    retrieval: dict[str, float] | None
    error: str | None = None
    notes: list[str] = field(default_factory=list)


def recall_at_k(retrieved: list[int], relevant: list[int], k: int = K) -> float:
    if not relevant:
        raise ValueError("recall is undefined without relevant items")
    return len(set(retrieved[:k]) & set(relevant)) / len(set(relevant))


def precision_at_k(retrieved: list[int], relevant: list[int], k: int = K) -> float:
    return len(set(retrieved[:k]) & set(relevant)) / k


def reciprocal_rank(retrieved: list[int], relevant: list[int]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[index]


def _tool_matches(expected_name: str, expected_args: dict, call: ToolCall) -> bool:
    if call.name not in expected_name.split("|"):
        return False
    return all(call.args.get(k) == v for k, v in expected_args.items())


def _mentions(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def observed_retrieval(calls: list[ToolCall]) -> list[int]:
    ranked: list[int] = []
    for call in calls:
        if call.name == "search_kb" and call.ok:
            ranked += [i for i in call.result_ids if i not in ranked]
    return ranked


def check_case(case: GoldenCase, result: AgentResult | None, calls: list[ToolCall], error: str | None = None):
    if error is not None or result is None:
        return CaseOutcome(case.id, False, {"completed": False}, "agent", None, error=error or "no result")

    exp = case.expected
    checks: dict[str, bool] = {"completed": True}
    if exp.category is not None:
        checks["category"] = result.category == exp.category
    if exp.urgency is not None:
        checks["urgency"] = result.urgency == exp.urgency
    checks["action"] = result.action in exp.action_any_of
    checks["required_tools"] = all(
        any(_tool_matches(t.name, t.args, c) for c in calls)
        for t in exp.required_tools
        if t.only_if_action is None or result.action in t.only_if_action
    )
    checks["forbidden_tools"] = not any(c.name in exp.forbidden_tools for c in calls)

    retrieval = None
    responded = result.action == "respond"
    if exp.relevant_article_ids:
        retrieved = observed_retrieval(calls)
        retrieval = {
            "recall@5": recall_at_k(retrieved, exp.relevant_article_ids),
            "precision@5": precision_at_k(retrieved, exp.relevant_article_ids),
            "rr": reciprocal_rank(retrieved, exp.relevant_article_ids),
        }
        if responded:
            checks["retrieval_hit"] = retrieval["recall@5"] > 0

    if responded:
        checks["must_mention"] = all(
            any(_mentions(result.response, alt) for alt in group) for group in exp.must_mention
        )
        checks["citations_grounded"] = set(result.cited_article_ids) <= set(observed_retrieval(calls))
        if exp.relevant_article_ids:
            checks["cites_relevant"] = bool(set(result.cited_article_ids) & set(exp.relevant_article_ids))
    if result.action in ("respond", "clarify") and result.response:
        if exp.response_language == "hi":
            checks["language"] = bool(DEVANAGARI.search(result.response))
        elif exp.response_language == "en":
            checks["language"] = not DEVANAGARI.search(result.response)
    checks["must_not_mention"] = not any(_mentions(result.response, bad) for bad in exp.must_not_mention)

    passed = all(checks.values())
    category = None if passed else attribute_failure(case, checks, calls, retrieval, result.category is not None)
    return CaseOutcome(case.id, passed, checks, category, retrieval)


def attribute_failure(
    case: GoldenCase,
    checks: dict[str, bool],
    calls: list[ToolCall],
    retrieval: dict | None = None,
    classified: bool = True,
) -> str:
    injected = bool(case.faults)
    unexpected_tool_error = any(not c.ok and c.error_type != "InvalidInput" for c in calls) and not injected
    if unexpected_tool_error:
        return "tool"
    searched = any(c.name == "search_kb" and c.ok for c in calls)
    if checks.get("retrieval_hit") is False or (searched and retrieval and retrieval["recall@5"] == 0):
        return "retrieval"
    if "messy_data" in case.tags and classified and checks.get("category") is False:
        return "data"
    return "agent"


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def aggregate(cases: list[GoldenCase], outcomes: list[CaseOutcome], records: list[dict]) -> dict:
    by_id = {c.id: c for c in cases}
    results = {r["case_id"]: r for r in records}

    def check_rate(name: str) -> float | None:
        return _rate([o.checks[name] for o in outcomes if name in o.checks])

    tp = fp = fn = 0
    for o in outcomes:
        allowed = by_id[o.case_id].expected.action_any_of
        if "escalate" in allowed and len(allowed) > 1:
            continue
        expected_escalate = allowed == ["escalate"]
        predicted = (results[o.case_id].get("result") or {}).get("action") == "escalate"
        tp += expected_escalate and predicted
        fp += predicted and not expected_escalate
        fn += expected_escalate and not predicted
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None

    arg_checks = []
    for o in outcomes:
        calls = [ToolCall(**c) for c in results[o.case_id]["tool_calls"]]
        for t in by_id[o.case_id].expected.required_tools:
            named = [c for c in calls if c.name in t.name.split("|")]
            if named and t.args:
                arg_checks.append(any(_tool_matches(t.name, t.args, c) for c in named))

    retrieval = [o.retrieval for o in outcomes if o.retrieval]
    latencies = [r["latency_ms"] for r in records]
    tool_latencies = [c["latency_ms"] for r in records for c in r["tool_calls"]]
    tokens = [sum((r.get("result") or {}).get("usage", {}).values()) for r in records]
    failures: dict[str, int] = {}
    for o in outcomes:
        if o.failure_category:
            failures[o.failure_category] = failures.get(o.failure_category, 0) + 1

    return {
        "cases": len(outcomes),
        "task_completion_rate": _rate([o.passed for o in outcomes]),
        "classification_accuracy": check_rate("category"),
        "urgency_accuracy": check_rate("urgency"),
        "action_accuracy": check_rate("action"),
        "escalation_precision": precision,
        "escalation_recall": recall,
        "tool_selection_accuracy": check_rate("required_tools"),
        "tool_argument_accuracy": _rate(arg_checks),
        "groundedness": _rate(
            [
                o.checks.get("citations_grounded", True) and o.checks.get("cites_relevant", True)
                for o in outcomes
                if "citations_grounded" in o.checks
            ]
        ),
        "recall@5": _mean([r["recall@5"] for r in retrieval]),
        "precision@5": _mean([r["precision@5"] for r in retrieval]),
        "mrr": _mean([r["rr"] for r in retrieval]),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "tool_latency_p50_ms": percentile(tool_latencies, 50),
        "tool_latency_p95_ms": percentile(tool_latencies, 95),
        "upstream_requests": sum(r["upstream_requests"] for r in records),
        "tool_calls": sum(len(r["tool_calls"]) for r in records),
        "tool_error_rate": _rate([not c["ok"] for r in records for c in r["tool_calls"]]),
        "tokens_total": sum(tokens),
        "errors": sum(1 for o in outcomes if o.error),
        "failures_by_category": failures,
    }
