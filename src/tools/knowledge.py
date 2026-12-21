import asyncio
import os

from replay.cassette import RecordingEmbedder, ReplayEmbedder, active_cassette, mode
from retrieval.embeddings import EmbeddingError, make_embedder
from retrieval.hybrid import Retriever
from src.freshdesk.exceptions import FreshdeskError
from src.freshdesk.models import normalize_article
from src.tools import tickets
from src.tools.tickets import _failure, _invalid

KEYWORD_RETRIEVER = "freshdesk-keyword-v0"
SNIPPET_LENGTH = 300
MAX_K = 10

_lock = asyncio.Lock()
_index: tuple[object, Retriever] | None = None


def settings() -> dict:
    chunk = os.getenv("KB_CHUNK_WORDS", "80")
    return {
        "method": os.getenv("KB_RETRIEVER", "hybrid"),
        "embedder": os.getenv("KB_EMBEDDER", "hashing"),
        "chunk_words": None if chunk == "whole" else int(chunk),
        "weights": tuple(float(x) for x in os.getenv("KB_RRF_WEIGHTS", "1:1").split(":")),
    }


def describe() -> str:
    s = settings()
    if s["method"] == "keyword":
        return KEYWORD_RETRIEVER
    embedder = "" if s["method"] == "bm25" else f"+{s['embedder']}"
    chunking = f"chunk{s['chunk_words']}" if s["chunk_words"] else "whole"
    weighting = (
        f"-w{s['weights'][0]:g}:{s['weights'][1]:g}" if s["method"] == "hybrid" and s["weights"] != (1.0, 1.0) else ""
    )
    return f"{s['method']}{embedder}{weighting}-{chunking}"


def _embedder(s: dict):
    current = mode()
    if current == "replay":
        cassette = active_cassette()
        cassette.check_compatible({"embedder_spec": s["embedder"], "retriever": describe()})
        return ReplayEmbedder(cassette)
    embedder = make_embedder(s["embedder"])
    if current == "record":
        cassette = active_cassette()
        cassette.meta.update({"embedder_spec": s["embedder"], "embedder_name": embedder.name, "retriever": describe()})
        return RecordingEmbedder(embedder, cassette)
    return embedder


async def _retriever() -> Retriever:
    global _index
    client = tickets.get_client()
    async with _lock:
        if _index is None or _index[0] is not client:
            s = settings()
            articles = [normalize_article(a) for a in await client.iter_all_articles()]
            embedder = _embedder(s) if s["method"] != "bm25" else None
            retriever = await Retriever(articles, embedder, s["method"], s["chunk_words"], weights=s["weights"]).build()
            _index = (client, retriever)
        return _index[1]


async def warm() -> None:
    if settings()["method"] != "keyword":
        await _retriever()


def reset() -> None:
    global _index
    _index = None


def _retriever_error(exc: Exception) -> dict:
    return {"error": {"type": "RetrieverError", "message": str(exc), "retryable": False}}


async def _keyword_search(query: str, k: int) -> dict:
    raw = await tickets.get_client().search_solutions(query)
    articles = [normalize_article(a) for a in raw[:k]]
    return {
        "retriever": KEYWORD_RETRIEVER,
        "articles": [
            {"id": a["id"], "title": a["title"], "snippet": a["body"][:SNIPPET_LENGTH], "rank": i}
            for i, a in enumerate(articles, start=1)
        ],
    }


async def search_kb(query: str, k: int = 5) -> dict:
    """Search the help-centre knowledge base and return the most relevant articles.

    Use this to find policy and how-to information before answering a ticket.
    Pass a short description of the customer's problem. Returns up to k
    articles with id, title and a text snippet; call get_article for full text.
    """
    query = (query or "").strip()
    if not query:
        return _invalid("query must not be empty")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_K:
        return _invalid(f"k must be between 1 and {MAX_K}")
    try:
        if settings()["method"] == "keyword":
            return await _keyword_search(query, k)
        retriever = await _retriever()
        result = await retriever.search(query, k)
    except FreshdeskError as exc:
        return _failure(exc)
    except (EmbeddingError, ValueError) as exc:
        return _retriever_error(exc)
    return {
        "retriever": retriever.name,
        "articles": [
            {
                "id": aid,
                "title": retriever.articles[aid]["title"],
                "snippet": retriever.articles[aid]["body"][:SNIPPET_LENGTH],
                "rank": rank,
                "score": round(score, 4),
            }
            for rank, (aid, score) in enumerate(zip(result.article_ids, result.scores, strict=True), start=1)
        ],
    }
