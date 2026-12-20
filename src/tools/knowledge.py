from src.freshdesk.exceptions import FreshdeskError
from src.freshdesk.models import normalize_article
from src.tools import tickets
from src.tools.tickets import _failure, _invalid

RETRIEVER = "freshdesk-keyword-v0"
SNIPPET_LENGTH = 300
MAX_K = 10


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
        raw = await tickets.get_client().search_solutions(query)
    except FreshdeskError as exc:
        return _failure(exc)
    articles = [normalize_article(a) for a in raw[:k]]
    return {
        "retriever": RETRIEVER,
        "articles": [
            {"id": a["id"], "title": a["title"], "snippet": a["body"][:SNIPPET_LENGTH], "rank": i}
            for i, a in enumerate(articles, start=1)
        ],
    }
