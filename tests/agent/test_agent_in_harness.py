from agent.graph import ollama_agent, run_agent
from agent.llm import ScriptedLLM
from agent.state import Classification, Reply
from evals.runner import GOLDEN_PATH, load_golden, run_eval, run_metadata


def scripted() -> ScriptedLLM:
    return ScriptedLLM(
        {
            "Classification": lambda user: Classification(
                category="disputes",
                urgency="high",
                language="en",
                intent="contest chargeback",
                action="respond",
                search_query="proof of delivery",
                injection_suspected=False,
                reason="policy question",
            ),
            "Reply": lambda user: Reply(
                answerable=True,
                response="Upload the proof of delivery and invoice in Disputes within 7 days.",
                cited_article_ids=[5006],
            ),
        }
    )


async def scripted_agent(task, tools):
    result, _ = await run_agent(task, tools, scripted(), retry_delay_s=0.0)
    return result


async def test_agent_passes_cases_through_the_real_harness(mock_url):
    cases = [c for c in load_golden() if c.id in {"G09", "G23"}]
    run = await run_eval(scripted_agent, cases, mock_url)
    outcomes = {o.case_id: o for o in run["outcomes"]}
    assert outcomes["G09"].passed, outcomes["G09"].checks
    assert outcomes["G23"].passed, outcomes["G23"].checks
    g23 = next(r for r in run["records"] if r["case_id"] == "G23")
    assert len(g23["tool_calls"]) == 2
    assert run["metrics"]["tokens_total"] > 0


def test_ollama_agent_metadata_is_recorded_without_a_server():
    meta = run_metadata("agent.graph:ollama_agent", GOLDEN_PATH, ollama_agent)
    assert meta["model"].startswith("ollama/")
    assert meta["prompt_version"] == "v3"
    assert meta["llm_settings"]["temperature"] == 0.0
