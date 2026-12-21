import argparse
import json
from pathlib import Path

BASELINE_PATH = Path(__file__).parent / "baseline.json"

DEFAULT_THRESHOLDS = {
    "task_completion_rate": {"max_drop": 0.0},
    "classification_accuracy": {"max_drop": 0.04},
    "action_accuracy": {"max_drop": 0.04},
    "escalation_recall": {"max_drop": 0.0},
    "escalation_precision": {"max_drop": 0.1},
    "tool_selection_accuracy": {"max_drop": 0.0},
    "recall@5": {"max_drop": 0.05},
    "mrr": {"max_drop": 0.05},
    "tokens_total": {"max_increase_pct": 25.0},
}


def load_run(run_dir: Path) -> tuple[dict, dict, set[str]]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    passing = {r["case_id"] for r in records if r["outcome"]["passed"]}
    return summary["meta"], summary["metrics"], passing


def compare(metrics: dict, passing: set[str], baseline: dict) -> dict:
    regressions, improvements = [], []
    for key, rule in baseline.get("thresholds", DEFAULT_THRESHOLDS).items():
        old, new = baseline["metrics"].get(key), metrics.get(key)
        if old is None or new is None:
            continue
        if "max_drop" in rule:
            if new < old - rule["max_drop"] - 1e-9:
                regressions.append(f"{key}: {old:.3f} -> {new:.3f} (allowed drop {rule['max_drop']})")
            elif new > old + 1e-9:
                improvements.append(f"{key}: {old:.3f} -> {new:.3f}")
        if "max_increase_pct" in rule and old > 0:
            change = (new - old) / old * 100
            if change > rule["max_increase_pct"]:
                regressions.append(
                    f"{key}: {old:.0f} -> {new:.0f} (+{change:.0f}%, allowed +{rule['max_increase_pct']:.0f}%)"
                )
    was_passing = set(baseline.get("passing_cases", []))
    newly_failing = sorted(was_passing - passing)
    newly_passing = sorted(passing - was_passing)
    allowed = baseline.get("allow_newly_failing", 0)
    if len(newly_failing) > allowed:
        regressions.append(f"cases that passed in the baseline now fail: {', '.join(newly_failing)}")
    return {
        "ok": not regressions,
        "regressions": regressions,
        "improvements": improvements,
        "newly_failing": newly_failing,
        "newly_passing": newly_passing,
    }


def make_baseline(meta: dict, metrics: dict, passing: set[str], previous: dict | None = None) -> dict:
    keep = {k: metrics[k] for k in DEFAULT_THRESHOLDS if metrics.get(k) is not None}
    return {
        "agent": meta.get("agent"),
        "model": meta.get("model"),
        "prompt_version": meta.get("prompt_version"),
        "agent_version": meta.get("agent_version"),
        "retriever": meta.get("retriever"),
        "dataset_sha256": meta.get("dataset_sha256"),
        "source_run": meta.get("run_id"),
        "metrics": keep,
        "passing_cases": sorted(passing),
        "thresholds": (previous or {}).get("thresholds", DEFAULT_THRESHOLDS),
        "allow_newly_failing": (previous or {}).get("allow_newly_failing", 0),
    }


def render(result: dict) -> str:
    status = "PASS" if result["ok"] else "REGRESSION"
    lines = [f"## Baseline comparison: {status}", ""]
    for title, items in (
        ("Regressions", result["regressions"]),
        ("Improvements", result["improvements"]),
        ("Newly passing cases", result["newly_passing"]),
    ):
        lines.append(f"**{title}:** " + ("; ".join(items) if items else "none"))
    return "\n".join(lines) + "\n"


def check_run(run_dir: Path, baseline_path: Path = BASELINE_PATH) -> dict:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    meta, metrics, passing = load_run(run_dir)
    if baseline.get("dataset_sha256") and meta.get("dataset_sha256") != baseline["dataset_sha256"]:
        return {
            "ok": False,
            "regressions": ["dataset changed since the baseline; update the baseline"],
            "improvements": [],
            "newly_failing": [],
            "newly_passing": [],
        }
    return compare(metrics, passing, baseline)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare an eval run with the stored baseline")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--update", action="store_true", help="write this run as the new baseline")
    args = parser.parse_args(argv)
    if args.update:
        previous = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.exists() else None
        meta, metrics, passing = load_run(args.run_dir)
        args.baseline.write_text(
            json.dumps(make_baseline(meta, metrics, passing, previous), indent=2), encoding="utf-8"
        )
        print(f"Baseline written to {args.baseline} from {args.run_dir.name}")
        return 0
    result = check_run(args.run_dir, args.baseline)
    print(render(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
