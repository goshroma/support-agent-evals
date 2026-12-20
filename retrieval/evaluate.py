import argparse
import asyncio
import json
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path

from evals.metrics import percentile, precision_at_k, recall_at_k, reciprocal_rank
from mock_freshdesk.seed import load_store
from retrieval.embeddings import make_embedder
from retrieval.hybrid import Retriever
from src.freshdesk.models import normalize_article

QUERIES_PATH = Path(__file__).resolve().parent.parent / "evals" / "retrieval_queries.jsonl"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "evals" / "reports"
K = 5


def load_queries(path: Path = QUERIES_PATH) -> list[dict]:
    queries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    known = set(load_store().articles)
    for q in queries:
        unknown = set(q["relevant"]) - known
        if unknown:
            raise ValueError(f"{q['id']}: unknown article ids {sorted(unknown)}")
    return queries


def seed_articles() -> list[dict]:
    return [normalize_article(a) for a in load_store().articles.values()]


async def evaluate(retriever: Retriever, queries: list[dict]) -> dict:
    rows = []
    for q in queries:
        result = await retriever.search(q["query"], K)
        row = {"id": q["id"], "kind": q["kind"], "retrieved": result.article_ids, "latency_ms": result.latency_ms}
        if q["relevant"]:
            row |= {
                "recall@5": recall_at_k(result.article_ids, q["relevant"], K),
                "precision@5": precision_at_k(result.article_ids, q["relevant"], K),
                "rr": reciprocal_rank(result.article_ids, q["relevant"]),
            }
        rows.append(row)
    return {"rows": rows, "summary": summarize(rows)}


def _mean(values):
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if "rr" in r]
    kinds = sorted({r["kind"] for r in scored})
    return {
        "recall@5": _mean([r["recall@5"] for r in scored]),
        "precision@5": _mean([r["precision@5"] for r in scored]),
        "mrr": _mean([r["rr"] for r in scored]),
        "hit@1": _mean([float(r["rr"] == 1.0) for r in scored]),
        "latency_p50_ms": percentile([r["latency_ms"] for r in rows], 50),
        "latency_p95_ms": percentile([r["latency_ms"] for r in rows], 95),
        "mrr_by_kind": {k: _mean([r["rr"] for r in scored if r["kind"] == k]) for k in kinds},
        "scored_queries": len(scored),
        "no_answer_queries": len(rows) - len(scored),
    }


async def run_config(
    method: str,
    embedder_spec: str,
    chunk_words: int | None,
    queries: list[dict],
    weights: tuple[float, float] = (1.0, 1.0),
) -> dict:
    embedder = make_embedder(embedder_spec) if method != "bm25" else None
    tracemalloc.start()
    started = time.perf_counter()
    retriever = await Retriever(seed_articles(), embedder, method, chunk_words, weights=weights).build()
    build_ms = (time.perf_counter() - started) * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    result = await evaluate(retriever, queries)
    result["summary"] |= {"build_ms": build_ms, "index_peak_mb": peak / 1e6, "chunks": len(retriever.chunks)}
    return {"name": retriever.name, **result}


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) and value <= 1 else f"{value:.1f}"


def render(results: list[dict]) -> str:
    kinds = list(results[0]["summary"]["mrr_by_kind"])
    lines = [
        "| Config | Recall@5 | P@5 | MRR | Hit@1 | p50 ms | p95 ms | Build ms | Chunks |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        s = r["summary"]
        lines.append(
            f"| {r['name']} | {_fmt(s['recall@5'])} | {_fmt(s['precision@5'])} | {_fmt(s['mrr'])} | {_fmt(s['hit@1'])} "
            f"| {_fmt(s['latency_p50_ms'])} | {_fmt(s['latency_p95_ms'])} | {s['build_ms']:.0f} | {s['chunks']} |"
        )
    lines += ["", "MRR by query type:", "", "| Config | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    for r in results:
        lines.append(f"| {r['name']} | " + " | ".join(_fmt(r["summary"]["mrr_by_kind"][k]) for k in kinds) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare retrieval configurations on the labelled query set")
    parser.add_argument("--methods", default="bm25,vector,hybrid")
    parser.add_argument("--embedder", default="hashing", help="hashing or ollama:<model>")
    parser.add_argument("--chunk-words", default="80", help="comma-separated; 'whole' for one chunk per article")
    parser.add_argument("--rrf-weights", default="1:1", help="bm25:vector weights for hybrid, comma-separated")
    parser.add_argument("--out", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    queries = load_queries()
    sizes = [None if s == "whole" else int(s) for s in args.chunk_words.split(",")]
    weightings = [tuple(float(x) for x in w.split(":")) for w in args.rrf_weights.split(",")]
    configs = []
    for size in sizes:
        for method in args.methods.split(","):
            for weights in weightings if method == "hybrid" else [(1.0, 1.0)]:
                configs.append((method, size, weights))
    results = [asyncio.run(run_config(m, args.embedder, s, queries, w)) for m, s, w in configs]
    table = render(results)
    print(table)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target = args.out / f"retrieval-{stamp}"
    target.mkdir(parents=True, exist_ok=True)
    (target / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (target / "summary.md").write_text(table, encoding="utf-8")
    print(f"Report: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
