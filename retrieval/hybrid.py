import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from retrieval.bm25 import BM25
from retrieval.chunking import Chunk, chunk_articles
from retrieval.embeddings import Embedder

Method = Literal["bm25", "vector", "hybrid"]
RRF_K = 60
CANDIDATES = 20


def reciprocal_rank_fusion(
    rankings: list[list[int]], k: int = RRF_K, weights: list[float] | None = None
) -> list[tuple[int, float]]:
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def chunks_to_articles(ranked_chunks: list[tuple[int, float]], chunks: list[Chunk]) -> list[tuple[int, float]]:
    best: dict[int, float] = {}
    for index, score in ranked_chunks:
        article_id = chunks[index].article_id
        if article_id not in best:
            best[article_id] = score
    return list(best.items())


@dataclass
class SearchResult:
    article_ids: list[int]
    scores: list[float]
    latency_ms: float
    debug: dict = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        articles: list[dict],
        embedder: Embedder | None = None,
        method: Method = "hybrid",
        chunk_words: int | None = 80,
        rrf_k: int = RRF_K,
        weights: tuple[float, float] = (1.0, 1.0),
    ):
        if method != "bm25" and embedder is None:
            raise ValueError(f"method {method!r} needs an embedder")
        self.articles = {a["id"]: a for a in articles}
        self.embedder = embedder
        self.method = method
        self.chunk_words = chunk_words
        self.rrf_k = rrf_k
        self.weights = weights
        self.chunks = chunk_articles(articles, chunk_words)
        self.bm25 = BM25([c.indexed_text for c in self.chunks])
        self.matrix: np.ndarray | None = None

    @property
    def name(self) -> str:
        embedder = f"+{self.embedder.name}" if self.embedder and self.method != "bm25" else ""
        chunking = f"chunk{self.chunk_words}" if self.chunk_words else "whole"
        weighting = (
            f"-w{self.weights[0]:g}:{self.weights[1]:g}"
            if self.method == "hybrid" and self.weights != (1.0, 1.0)
            else ""
        )
        return f"{self.method}{embedder}{weighting}-{chunking}"

    async def build(self) -> "Retriever":
        if self.embedder is not None and self.method != "bm25":
            self.matrix = await self.embedder.embed([c.indexed_text for c in self.chunks])
        return self

    async def _vector_ranking(self, query: str) -> list[tuple[int, float]]:
        if self.matrix is None:
            raise RuntimeError("call build() before vector search")
        query_vec = (await self.embedder.embed([query], cache=False))[0]
        sims = self.matrix @ query_vec
        order = np.argsort(-sims, kind="stable")[:CANDIDATES]
        return [(int(i), float(sims[i])) for i in order]

    async def search(self, query: str, k: int = 5) -> SearchResult:
        started = time.perf_counter()
        debug: dict = {}
        if self.method == "bm25":
            ranked = self.bm25.search(query, CANDIDATES)
        elif self.method == "vector":
            ranked = await self._vector_ranking(query)
        else:
            lexical = self.bm25.search(query, CANDIDATES)
            semantic = await self._vector_ranking(query)
            ranked = reciprocal_rank_fusion(
                [[i for i, _ in lexical], [i for i, _ in semantic]], self.rrf_k, list(self.weights)
            )
            debug = {
                "bm25": [self.chunks[i].article_id for i, _ in lexical[:k]],
                "vector": [self.chunks[i].article_id for i, _ in semantic[:k]],
            }
        articles = chunks_to_articles(ranked, self.chunks)[:k]
        return SearchResult(
            article_ids=[a for a, _ in articles],
            scores=[s for _, s in articles],
            latency_ms=(time.perf_counter() - started) * 1000,
            debug=debug,
        )
