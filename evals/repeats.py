import statistics

HEADLINE = [
    "task_completion_rate",
    "classification_accuracy",
    "action_accuracy",
    "escalation_precision",
    "escalation_recall",
    "recall@5",
    "mrr",
    "latency_p50_ms",
    "latency_p95_ms",
    "tokens_total",
]


def summarize_repeats(runs: list[dict]) -> dict:
    metrics = {}
    for key in HEADLINE:
        values = [r["metrics"][key] for r in runs if r["metrics"].get(key) is not None]
        if values:
            metrics[key] = {
                "mean": statistics.fmean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
            }
    passes: dict[str, list[bool]] = {}
    for run in runs:
        for outcome in run["outcomes"]:
            passes.setdefault(outcome.case_id, []).append(outcome.passed)
    flaky = {cid: sum(p) for cid, p in passes.items() if 0 < sum(p) < len(p)}
    always_fail = sorted(cid for cid, p in passes.items() if not any(p))
    return {"runs": len(runs), "metrics": metrics, "flaky": flaky, "always_fail": always_fail}


def _fmt(value: float, key: str) -> str:
    return f"{value:.0f}" if key.endswith("_ms") or key == "tokens_total" else f"{value:.3f}"


def render_repeats(meta: dict, summary: dict) -> str:
    n = summary["runs"]
    lines = [
        f"# {n} repeated runs of `{meta['agent']}`",
        "",
        f"Dataset `{meta['dataset']}` · retriever `{meta['retriever']}`"
        + (f" · model `{meta['model']}` · prompts `{meta['prompt_version']}`" if "model" in meta else ""),
        "",
        "| Metric | Mean | Std | Min | Max |",
        "|---|---|---|---|---|",
    ]
    for key, m in summary["metrics"].items():
        lines.append(f"| {key} | " + " | ".join(_fmt(m[stat], key) for stat in ("mean", "std", "min", "max")) + " |")
    flaky = ", ".join(f"{cid} ({k}/{n})" for cid, k in sorted(summary["flaky"].items())) or "none"
    lines += [
        "",
        f"Flaky cases (passed k of {n} runs): {flaky}",
        "",
        f"Failed every run: {', '.join(summary['always_fail']) or 'none'}",
    ]
    return "\n".join(lines) + "\n"
