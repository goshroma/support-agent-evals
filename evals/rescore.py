import argparse
import json
from pathlib import Path

from evals.metrics import aggregate, check_case
from evals.runner import GOLDEN_PATH, load_golden, render_markdown
from evals.schema import AgentResult, ToolCall


def rescore(results_path: Path, golden_path: Path = GOLDEN_PATH) -> dict:
    cases = {c.id: c for c in load_golden(golden_path)}
    records = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [r["case_id"] for r in records if r["case_id"] not in cases]
    if missing:
        raise ValueError(f"cases no longer in the golden set: {missing}")
    outcomes = []
    for record in records:
        result = AgentResult(**record["result"]) if record["result"] else None
        calls = [ToolCall(**c) for c in record["tool_calls"]]
        outcome = check_case(cases[record["case_id"]], result, calls, record["error"])
        record["outcome"] = outcome.__dict__
        outcomes.append(outcome)
    used = [cases[r["case_id"]] for r in records]
    return {"records": records, "outcomes": outcomes, "metrics": aggregate(used, outcomes, records)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-score a stored run against the current golden set and checks")
    parser.add_argument("run_dir", type=Path, help="an evals/reports/<run_id> directory")
    args = parser.parse_args(argv)
    meta = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))["meta"]
    run = rescore(args.run_dir / "results.jsonl")
    meta = {**meta, "run_id": f"{meta['run_id']} (rescored)"}
    print(render_markdown(meta, run["metrics"], run["records"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
