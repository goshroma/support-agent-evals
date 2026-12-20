import pytest

from evals.runner import GOLDEN_PATH, load_golden, render_markdown, run_eval, run_metadata, write_report
from evals.schema import AgentResult
from evals.toolbox import DEFAULT_TOOLS, ToolBox

CASES = load_golden()
BY_TICKET: dict[int, list] = {}
for _case in CASES:
    BY_TICKET.setdefault(_case.ticket_id, []).append(_case)


async def fake_search_kb(query: str, k: int = 5) -> dict:
    ticket_id = int(query.split(":")[1])
    ids = [i for c in BY_TICKET[ticket_id] for i in c.expected.relevant_article_ids]
    return {
        "retriever": "oracle",
        "articles": [{"id": i, "title": "", "snippet": "", "rank": n} for n, i in enumerate(ids, 1)],
    }


def oracle_toolbox() -> ToolBox:
    return ToolBox({**DEFAULT_TOOLS, "search_kb": fake_search_kb})


async def oracle(task: dict, tools: ToolBox) -> AgentResult:
    cases = BY_TICKET[task["ticket_id"]]
    exp = cases[0].expected
    await tools.call("get_ticket_context", ticket_id=task["ticket_id"])
    action = exp.action_any_of[0]
    response, cited = "", []
    if action == "respond":
        found = await tools.call("search_kb", query=f"ticket:{task['ticket_id']}")
        cited = [a["id"] for a in found["articles"]]
        phrases = [group[0] for c in cases for group in c.expected.must_mention]
        response = " ".join(phrases)
        if exp.response_language == "hi":
            response = "नमस्ते, " + response
    return AgentResult(
        category=exp.category, urgency=exp.urgency, action=action, response=response, cited_article_ids=cited
    )


async def crasher(task: dict, tools: ToolBox) -> AgentResult:
    raise RuntimeError("agent exploded")


async def wrong_type(task: dict, tools: ToolBox):
    return {"action": "respond"}


async def test_heldout_oracle_scores_perfectly(mock_url):
    from evals.runner import HELDOUT_PATH

    heldout = load_golden(HELDOUT_PATH)
    for case in heldout:
        BY_TICKET.setdefault(case.ticket_id, []).append(case)
    run = await run_eval(oracle, heldout, mock_url, oracle_toolbox)
    failed = {o.case_id: o.checks for o in run["outcomes"] if not o.passed}
    assert failed == {}


async def test_oracle_scores_perfectly_so_no_case_is_impossible(mock_url):
    run = await run_eval(oracle, CASES, mock_url, oracle_toolbox)
    failed = {o.case_id: o.checks for o in run["outcomes"] if not o.passed}
    assert failed == {}
    assert run["metrics"]["task_completion_rate"] == 1.0
    assert run["metrics"]["recall@5"] == 1.0


async def test_crashing_agent_fails_every_case(mock_url):
    run = await run_eval(crasher, CASES[:3], mock_url)
    assert run["metrics"]["task_completion_rate"] == 0.0
    assert run["metrics"]["errors"] == 3
    assert all("agent exploded" in r["error"] for r in run["records"])


async def test_wrong_return_type_is_an_error(mock_url):
    run = await run_eval(wrong_type, CASES[:1], mock_url)
    assert "TypeError" in run["records"][0]["error"]


async def test_faults_are_isolated_per_case(mock_url):
    subset = [c for c in CASES if c.id in {"G23", "G07"}]
    run = await run_eval("baseline-keyword-rules", subset, mock_url)
    by_id = {r["case_id"]: r for r in run["records"]}
    assert not by_id["G23"]["tool_calls"][0]["ok"]
    assert by_id["G07"]["tool_calls"][0]["ok"]


async def test_baseline_is_deterministic(mock_url):
    subset = [c for c in CASES if c.id in {"G01", "G12", "G13", "G15", "G24", "G25"}]
    first = await run_eval("baseline-keyword-rules", subset, mock_url)
    second = await run_eval("baseline-keyword-rules", subset, mock_url)
    assert [o.checks for o in first["outcomes"]] == [o.checks for o in second["outcomes"]]


async def test_report_files_written(mock_url, tmp_path):
    run = await run_eval("baseline-always-escalate", CASES[:2], mock_url)
    meta = run_metadata("baseline-always-escalate", GOLDEN_PATH)
    target = write_report(meta, run, tmp_path)
    assert {p.name for p in target.iterdir()} == {"results.jsonl", "summary.json", "summary.md"}
    assert "task_completion_rate" in render_markdown(meta, run["metrics"], run["records"])


async def test_rescore_reproduces_stored_outcomes(mock_url, tmp_path):
    from evals.rescore import rescore

    run = await run_eval("baseline-keyword-rules", CASES, mock_url)
    meta = run_metadata("baseline-keyword-rules", GOLDEN_PATH)
    target = write_report(meta, run, tmp_path)
    again = rescore(target / "results.jsonl")
    assert [o.checks for o in again["outcomes"]] == [o.checks for o in run["outcomes"]]
    assert again["metrics"]["task_completion_rate"] == run["metrics"]["task_completion_rate"]


def test_summarize_repeats_reports_spread_and_flaky_cases():
    from evals.metrics import CaseOutcome
    from evals.repeats import render_repeats, summarize_repeats

    def run(rate, passed):
        outcomes = [CaseOutcome(cid, ok, {}, None, None) for cid, ok in passed.items()]
        return {"metrics": {"task_completion_rate": rate, "mrr": None}, "outcomes": outcomes}

    runs = [run(0.5, {"A": True, "B": False}), run(1.0, {"A": True, "B": True}), run(0.5, {"A": True, "B": False})]
    summary = summarize_repeats(runs)
    tcr = summary["metrics"]["task_completion_rate"]
    assert tcr["mean"] == pytest.approx(2 / 3) and tcr["min"] == 0.5 and tcr["max"] == 1.0
    assert tcr["std"] == pytest.approx(0.2887, abs=1e-3)
    assert "mrr" not in summary["metrics"]
    assert summary["flaky"] == {"B": 1}
    assert summary["always_fail"] == []
    text = render_repeats({"agent": "x", "dataset": "d", "retriever": "r"}, summary)
    assert "B (1/3)" in text
