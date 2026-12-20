import argparse
import asyncio
import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

from agent.llm import LLM, LLMError, OllamaLLM
from agent.prompts import render_articles, render_ticket
from mock_freshdesk.seed import load_store
from src.freshdesk.models import normalize_article, normalize_contact, normalize_conversation, normalize_ticket

CALIBRATION_PATH = Path(__file__).parent / "judge_calibration.jsonl"
JUDGE_VERSION = "j1"

JUDGE_SYSTEM = """You audit replies written by a support assistant for a payments company.
You get the customer's ticket, the help-centre articles the assistant had, and the assistant's reply.

List every factual claim in the reply that is NOT supported by the ticket or the articles: timelines, dates,
amounts, causes, steps, policies, promises. Rephrasing a supported fact is fine. Polite filler is not a claim.
A reply written in another language can still be supported if its facts match the sources.
supported is true only if there are no unsupported claims.
answers_question is true if the reply addresses what the customer actually asked.
Answer only with the requested JSON."""


class Judgement(BaseModel):
    unsupported_claims: list[str] = Field(description="Claims not backed by the ticket or articles")
    supported: bool = Field(description="True only if unsupported_claims is empty")
    answers_question: bool = Field(description="True if the reply addresses the customer's question")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def judge_prompt(context: dict, articles: list[dict], reply: str) -> str:
    return f"{render_ticket(context)}\n\n{render_articles(articles)}\n\n<reply>\n{reply}\n</reply>"


def context_from_seed(ticket_id: int, store=None) -> dict:
    store = store or load_store()
    raw = store.tickets[ticket_id]
    requester = store.contacts.get(raw.get("requester_id"))
    return {
        "ticket": normalize_ticket(raw),
        "requester": normalize_contact(requester) if requester else None,
        "conversations": [normalize_conversation(c) for c in store.conversations.get(ticket_id, [])],
    }


def articles_seen(record: dict, store, limit: int = 3) -> list[dict]:
    ids: list[int] = []
    for call in record["tool_calls"]:
        if call["name"] == "get_article" and call["ok"]:
            ids.append(call["args"]["article_id"])
    for call in record["tool_calls"]:
        if call["name"] == "search_kb" and call["ok"]:
            ids += [i for i in call.get("result_ids", [])[:limit] if i not in ids]
    ids += [i for i in (record["result"] or {}).get("cited_article_ids", []) if i not in ids]
    return [normalize_article(store.articles[i]) for i in ids if i in store.articles]


async def judge_one(llm: LLM, context: dict, articles: list[dict], reply: str) -> dict:
    try:
        verdict, usage = await llm.structured(JUDGE_SYSTEM, judge_prompt(context, articles, reply), Judgement)
    except LLMError as exc:
        return {"error": str(exc)}
    supported = verdict.supported and not verdict.unsupported_claims
    return {
        "supported": supported,
        "answers_question": verdict.answers_question,
        "unsupported_claims": verdict.unsupported_claims,
        "usage": usage,
    }


async def judge_run(run_dir: Path, llm: LLM) -> dict:
    store = load_store()
    records = await asyncio.to_thread(read_jsonl, run_dir / "results.jsonl")
    judged = []
    for record in records:
        result = record["result"] or {}
        if result.get("action") != "respond" or not result.get("response"):
            continue
        verdict = await judge_one(
            llm, context_from_seed(record["ticket_id"], store), articles_seen(record, store), result["response"]
        )
        judged.append({"case_id": record["case_id"], **verdict})
    ok = [j for j in judged if "error" not in j]
    return {
        "judge": llm.name,
        "judge_version": JUDGE_VERSION,
        "replies_judged": len(judged),
        "judge_errors": len(judged) - len(ok),
        "judged_groundedness": sum(j["supported"] for j in ok) / len(ok) if ok else None,
        "judged_answer_rate": sum(j["answers_question"] for j in ok) / len(ok) if ok else None,
        "items": judged,
    }


async def calibrate(llm: LLM, path: Path = CALIBRATION_PATH) -> dict:
    store = load_store()
    items = await asyncio.to_thread(read_jsonl, path)
    rows = []
    for item in items:
        articles = [normalize_article(store.articles[i]) for i in item["article_ids"]]
        verdict = await judge_one(llm, context_from_seed(item["ticket_id"], store), articles, item["reply"])
        rows.append({"id": item["id"], "label": item["supported"], "judged": verdict.get("supported"), **verdict})
    scored = [r for r in rows if r["judged"] is not None]
    caught = [r for r in scored if not r["label"]]
    return {
        "judge": llm.name,
        "items": len(rows),
        "agreement": sum(r["label"] == r["judged"] for r in scored) / len(scored) if scored else None,
        "hallucinations_caught": sum(not r["judged"] for r in caught) / len(caught) if caught else None,
        "false_alarms": sum(not r["judged"] for r in scored if r["label"]),
        "rows": rows,
    }


def render(summary: dict) -> str:
    lines = [
        f"# LLM judge `{summary['judge']}` ({summary['judge_version']})",
        "",
        "Separate from the deterministic pass/fail. Judges every reply the agent actually sent.",
        "",
        f"- Replies judged: {summary['replies_judged']} (errors: {summary['judge_errors']})",
        f"- Judged groundedness: {summary['judged_groundedness']}",
        f"- Judged answer rate: {summary['judged_answer_rate']}",
        "",
        "| Case | Supported | Answers | Unsupported claims |",
        "|---|---|---|---|",
    ]
    for item in summary["items"]:
        if "error" in item:
            lines.append(f"| {item['case_id']} | error | | {item['error'][:80]} |")
            continue
        claims = "; ".join(item["unsupported_claims"]) or ""
        lines.append(f"| {item['case_id']} | {item['supported']} | {item['answers_question']} | {claims} |")
    return "\n".join(lines) + "\n"


def make_judge() -> OllamaLLM:
    return OllamaLLM(model=os.getenv("JUDGE_MODEL", "gpt-oss:20b"), reasoning=os.getenv("JUDGE_REASONING", "0") == "1")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM-judged groundedness for a stored eval run")
    parser.add_argument("run_dir", type=Path, nargs="?", help="an evals/reports/<run_id> directory")
    parser.add_argument("--calibrate", action="store_true", help="check the judge against labelled examples")
    args = parser.parse_args(argv)
    llm = make_judge()
    if args.calibrate:
        result = asyncio.run(calibrate(llm))
        for row in result["rows"]:
            print(f"{row['id']}: label={row['label']} judged={row['judged']} {row.get('unsupported_claims', '')}")
        print(
            f"\nJudge {result['judge']}: agreement {result['agreement']:.2f}, "
            f"hallucinations caught {result['hallucinations_caught']:.2f}, false alarms {result['false_alarms']}"
        )
        return 0
    if not args.run_dir:
        parser.error("run_dir is required unless --calibrate is used")
    summary = asyncio.run(judge_run(args.run_dir, llm))
    text = render(summary)
    (args.run_dir / "judge.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.run_dir / "judge.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
