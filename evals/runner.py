import argparse
import asyncio
import hashlib
import importlib
import json
import platform
import subprocess
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import httpx

from evals.baselines import AGENTS
from evals.metrics import CaseOutcome, aggregate, check_case
from evals.repeats import render_repeats, summarize_repeats
from evals.schema import AgentResult, GoldenCase
from evals.toolbox import ToolBox
from mock_freshdesk.app import DEFAULT_API_KEY
from mock_freshdesk.seed import load_store
from mock_freshdesk.server import running_mock
from replay.cassette import CassetteError, active_cassette, mode
from src.freshdesk.client import FreshdeskClient, RetryPolicy
from src.tools import knowledge, tickets

GOLDEN_PATH = Path(__file__).parent / "golden.jsonl"
HELDOUT_PATH = Path(__file__).parent / "heldout.jsonl"
REPORTS_DIR = Path(__file__).parent / "reports"
EVAL_POLICY = RetryPolicy(max_retries=2, base_backoff=0.1, max_wait=5.0, deadline=20.0)
EVAL_TIMEOUT_S = 2.0
CASE_TIMEOUT_S = 120.0

Agent = Callable[[dict, ToolBox], Awaitable[AgentResult]]


class GoldenDatasetError(ValueError):
    pass


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenCase]:
    store = load_store()
    cases, seen = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = GoldenCase.model_validate_json(line)
        except ValueError as exc:
            raise GoldenDatasetError(f"line {number}: {exc}") from exc
        if case.id in seen:
            raise GoldenDatasetError(f"line {number}: duplicate id {case.id}")
        if case.ticket_id not in store.tickets:
            raise GoldenDatasetError(f"{case.id}: ticket {case.ticket_id} not in seed data")
        missing = set(case.expected.relevant_article_ids) - set(store.articles)
        if missing:
            raise GoldenDatasetError(f"{case.id}: unknown article ids {sorted(missing)}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise GoldenDatasetError("golden dataset is empty")
    return cases


def resolve_agent(name: str) -> Agent:
    if name in AGENTS:
        return AGENTS[name]
    if ":" in name:
        module, attr = name.split(":", 1)
        return getattr(importlib.import_module(module), attr)
    raise ValueError(f"unknown agent {name!r}; use one of {sorted(AGENTS)} or module:function")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


async def run_case(
    case: GoldenCase, agent: Agent, control: httpx.AsyncClient, toolbox_factory: Callable[[], ToolBox] = ToolBox
) -> tuple[CaseOutcome, dict]:
    (await control.delete("/__mock/faults")).raise_for_status()
    if case.faults:
        (await control.post("/__mock/faults", json={"rules": case.faults})).raise_for_status()
    tools = toolbox_factory()
    result, error = None, None
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(agent({"ticket_id": case.ticket_id}, tools), CASE_TIMEOUT_S)
        if not isinstance(result, AgentResult):
            raise TypeError(f"agent returned {type(result).__name__}, expected AgentResult")
    except Exception as exc:
        result, error = None, f"{type(exc).__name__}: {exc}"
    latency_ms = (time.perf_counter() - started) * 1000
    upstream = len((await control.get("/__mock/requests")).json())
    outcome = check_case(case, result, tools.calls, error)
    record = {
        "case_id": case.id,
        "ticket_id": case.ticket_id,
        "tags": case.tags,
        "faults": case.faults,
        "result": result.model_dump() if result else None,
        "error": error,
        "tool_calls": [c.model_dump() for c in tools.calls],
        "latency_ms": latency_ms,
        "upstream_requests": upstream,
        "outcome": asdict(outcome),
    }
    return outcome, record


async def run_eval(
    agent: str | Agent,
    cases: list[GoldenCase],
    mock_url: str,
    toolbox_factory: Callable[[], ToolBox] = ToolBox,
) -> dict:
    agent = resolve_agent(agent) if isinstance(agent, str) else agent
    client = FreshdeskClient(f"{mock_url}/api/v2", DEFAULT_API_KEY, timeout=EVAL_TIMEOUT_S, policy=EVAL_POLICY)
    previous = tickets._client
    tickets._client = client
    outcomes, records = [], []
    if mode() == "replay":
        active_cassette().rewind()
    try:
        knowledge.reset()
        await knowledge.warm()
        async with httpx.AsyncClient(base_url=mock_url, timeout=10) as control:
            for case in cases:
                outcome, record = await run_case(case, agent, control, toolbox_factory)
                outcomes.append(outcome)
                records.append(record)
            await control.delete("/__mock/faults")
    finally:
        tickets._client = previous
        await client.aclose()
    metrics = aggregate(cases, outcomes, records)
    if mode() == "replay":
        metrics["cassette_unused"] = active_cassette().unused_llm()
    return {"outcomes": outcomes, "records": records, "metrics": metrics}


def run_metadata(agent_name: str, golden_path: Path, agent: Agent | None = None) -> dict:
    started = datetime.now(UTC)
    meta = {
        "run_id": f"{started.strftime('%Y%m%dT%H%M%SZ')}-{agent_name.replace(':', '.')}",
        "agent": agent_name,
        "started_at": started.isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "dataset": golden_path.name,
        "dataset_sha256": hashlib.sha256(golden_path.read_bytes()).hexdigest()[:16],
        "retriever": knowledge.describe(),
        "retry_policy": asdict(EVAL_POLICY),
        "client_timeout_s": EVAL_TIMEOUT_S,
        "python": platform.python_version(),
    }
    describe = getattr(agent, "metadata", None)
    if callable(describe):
        meta.update(describe())
    return meta


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}" if value <= 1 else f"{value:.0f}"
    return str(value)


def render_markdown(meta: dict, metrics: dict, records: list[dict]) -> str:
    lines = [
        f"# Eval run `{meta['run_id']}`",
        "",
        f"Agent `{meta['agent']}` · commit `{meta['git_commit']}` · dataset `{meta['dataset']}` "
        f"(`{meta['dataset_sha256']}`) · retriever `{meta['retriever']}`"
        + (f" · model `{meta['model']}` · prompts `{meta['prompt_version']}`" if "model" in meta else ""),
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    lines += [f"| {k} | {_fmt(v)} |" for k, v in metrics.items() if k != "failures_by_category"]
    lines += ["", "## Failures by category", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(metrics["failures_by_category"].items())] or ["- none"]
    tags: dict[str, list[bool]] = {}
    for r in records:
        for tag in r["tags"]:
            tags.setdefault(tag, []).append(r["outcome"]["passed"])
    lines += ["", "## Pass rate by tag", "", "| Tag | Passed |", "|---|---|"]
    lines += [f"| {t} | {sum(v)}/{len(v)} |" for t, v in sorted(tags.items())]
    failed = [r for r in records if not r["outcome"]["passed"]]
    lines += ["", "## Failed cases", "", "| Case | Category | Failed checks | Path | Error |", "|---|---|---|---|---|"]
    for r in failed:
        checks = ", ".join(k for k, ok in r["outcome"]["checks"].items() if not ok)
        path = " → ".join((r["result"] or {}).get("trace", []))
        lines.append(
            f"| {r['case_id']} | {r['outcome']['failure_category']} | {checks} | {path} | {r['error'] or ''} |"
        )
    if not failed:
        lines.append("| none | | | | |")
    return "\n".join(lines) + "\n"


def write_report(meta: dict, run: dict, out_dir: Path) -> Path:
    target = out_dir / meta["run_id"]
    target.mkdir(parents=True, exist_ok=True)
    with (target / "results.jsonl").open("w", encoding="utf-8") as fh:
        for record in run["records"]:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {"meta": meta, "metrics": run["metrics"]}
    (target / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (target / "summary.md").write_text(render_markdown(meta, run["metrics"], run["records"]), encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the golden dataset against an agent")
    parser.add_argument("--agent", default="baseline-keyword-rules")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--cases", help="comma-separated case ids to run")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR)
    parser.add_argument("--baseline", type=Path, help="fail if this run regresses against a baseline file")
    parser.add_argument(
        "--repeat", type=int, default=1, help="run the whole dataset N times and report mean and spread"
    )
    args = parser.parse_args(argv)

    cases = load_golden(args.golden)
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c.id in wanted]
        if missing := wanted - {c.id for c in cases}:
            raise SystemExit(f"unknown case ids: {sorted(missing)}")
    agent = resolve_agent(args.agent)
    dataset_sha = hashlib.sha256(args.golden.read_bytes()).hexdigest()[:16]
    if mode() == "record" and args.repeat > 1:
        raise SystemExit("record one run at a time: --repeat must be 1 when AGENT_LLM_MODE=record")
    if mode() == "replay" and not args.cases:
        try:
            active_cassette().check_compatible({"dataset_sha256": dataset_sha})
        except CassetteError as exc:
            raise SystemExit(str(exc)) from exc
    runs, errors = [], 0
    with running_mock() as url:
        for index in range(args.repeat):
            meta = run_metadata(args.agent, args.golden, agent)
            if args.repeat > 1:
                meta["run_id"] += f"-r{index + 1}"
            run = asyncio.run(run_eval(agent, cases, url))
            target = write_report(meta, run, args.out)
            errors += run["metrics"]["errors"] + (0 if args.cases else run["metrics"].get("cassette_unused", 0))
            runs.append(run)
            print((target / "summary.md").read_text(encoding="utf-8"))
            print(f"Report: {target}")
    if mode() == "record":
        cassette = active_cassette()
        cassette.meta.update({"dataset": args.golden.name, "dataset_sha256": dataset_sha, "cases": len(cases)})
        cassette.save()
        print(f"Cassette saved: {cassette.directory} ({sum(len(v) for v in cassette.llm.values())} LLM calls)")
    if args.baseline:
        from evals.compare import check_run, render

        verdict = check_run(target, args.baseline)
        print(render(verdict))
        errors += 0 if verdict["ok"] else 1
    if args.repeat > 1:
        summary = summarize_repeats(runs)
        text = render_repeats(meta, summary)
        target = args.out / f"{meta['run_id'].rsplit('-r', 1)[0]}-x{args.repeat}"
        target.mkdir(parents=True, exist_ok=True)
        (target / "summary.md").write_text(text, encoding="utf-8")
        (target / "summary.json").write_text(json.dumps({"meta": meta, **summary}, indent=2), encoding="utf-8")
        print(text)
        print(f"Repeat report: {target}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
