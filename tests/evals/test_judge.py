import json

from agent.llm import LLMError, ScriptedLLM
from evals.judge import (
    CALIBRATION_PATH,
    Judgement,
    articles_seen,
    calibrate,
    context_from_seed,
    judge_prompt,
    judge_run,
)
from mock_freshdesk.seed import load_store


def keyword_judge(
    bad_words=("holiday", "fee of", "definitely", "servers were down", "Since the payment failed", "फायदे"),
):
    def verdict(user):
        reply = user.split("<reply>")[1]
        claims = [w for w in bad_words if w in reply]
        return Judgement(unsupported_claims=claims, supported=not claims, answers_question=True)

    return ScriptedLLM({"Judgement": verdict}, name="keyword-judge")


def test_calibration_set_is_balanced_and_valid():
    items = [json.loads(line) for line in CALIBRATION_PATH.read_text(encoding="utf-8").splitlines()]
    store = load_store()
    assert len(items) >= 10
    assert sum(i["supported"] for i in items) == sum(not i["supported"] for i in items)
    assert all(i["ticket_id"] in store.tickets and set(i["article_ids"]) <= set(store.articles) for i in items)


def test_judge_prompt_contains_ticket_articles_and_reply():
    context = context_from_seed(102)
    prompt = judge_prompt(context, [], "Reply text")
    assert "7492 1100 2233" in prompt and prompt.endswith("<reply>\nReply text\n</reply>")


async def test_calibration_scores_a_judge():
    result = await calibrate(keyword_judge())
    assert result["agreement"] == 1.0
    assert result["hallucinations_caught"] == 1.0
    assert result["false_alarms"] == 0


async def test_calibration_detects_a_lenient_judge():
    lenient = ScriptedLLM(
        {"Judgement": lambda user: Judgement(unsupported_claims=[], supported=True, answers_question=True)}
    )
    result = await calibrate(lenient)
    assert result["hallucinations_caught"] == 0.0
    assert result["agreement"] == 0.5


async def test_supported_flag_cannot_contradict_listed_claims():
    contradictory = ScriptedLLM(
        {"Judgement": lambda user: Judgement(unsupported_claims=["x"], supported=True, answers_question=True)}
    )
    result = await calibrate(contradictory)
    assert all(row["judged"] is False for row in result["rows"])


def _record(case_id, ticket_id, action, response, calls):
    return {
        "case_id": case_id,
        "ticket_id": ticket_id,
        "result": {"action": action, "response": response, "cited_article_ids": [5004]},
        "tool_calls": calls,
    }


async def test_judge_run_only_judges_sent_replies(tmp_path):
    calls = [
        {"name": "search_kb", "ok": True, "args": {}, "result_ids": [5004, 5034, 5036, 5035]},
        {"name": "get_article", "ok": True, "args": {"article_id": 5004}},
    ]
    records = [
        _record("G07", 103, "respond", "Delayed due to the holiday on 10 Dec.", calls),
        _record("G16", 131, "escalate", "Escalated to a human agent: fraud.", []),
        _record("G09", 109, "respond", "Upload proof within 7 days.", calls),
    ]
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    summary = await judge_run(tmp_path, keyword_judge())
    assert summary["replies_judged"] == 2
    assert summary["judged_groundedness"] == 0.5
    assert summary["items"][0]["unsupported_claims"] == ["holiday"]


async def test_judge_errors_are_counted_not_hidden(tmp_path):
    record = _record("G01", 101, "respond", "text", [])
    (tmp_path / "results.jsonl").write_text(json.dumps(record), encoding="utf-8")
    failing = ScriptedLLM({"Judgement": lambda user: LLMError("bad json")})
    summary = await judge_run(tmp_path, failing)
    assert summary["judge_errors"] == 1 and summary["judged_groundedness"] is None


def test_articles_seen_prefers_what_the_agent_read():
    record = {
        "tool_calls": [
            {"name": "search_kb", "ok": True, "args": {}, "result_ids": [5001, 5019, 5020, 5021]},
            {"name": "get_article", "ok": True, "args": {"article_id": 5019}},
        ],
        "result": {"cited_article_ids": [5001]},
    }
    assert [a["id"] for a in articles_seen(record, load_store())] == [5019, 5001, 5020]
