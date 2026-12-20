import asyncio
import logging

from src.freshdesk.client import FreshdeskClient
from src.freshdesk.exceptions import FreshdeskError
from src.freshdesk.models import (
    normalize_article,
    normalize_contact,
    normalize_conversation,
    normalize_ticket,
)

logger = logging.getLogger("freshdesk.tools")

MAX_PER_PAGE = 50
SEARCH_PAGE_SIZE = 30
MAX_SEARCH_PAGE = 10
MAX_QUERY_LENGTH = 512

_client: FreshdeskClient | None = None


def get_client() -> FreshdeskClient:
    global _client
    if _client is None:
        _client = FreshdeskClient.from_env()
    return _client


async def close_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def _invalid(message: str) -> dict:
    return {"error": {"type": "InvalidInput", "message": message, "retryable": False}}


def _error_body(exc: FreshdeskError) -> dict:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "retryable": exc.retryable,
        "status": exc.status,
        "attempts": exc.attempts,
    }


def _failure(exc: FreshdeskError) -> dict:
    logger.warning("Tool failed: %s: %s", type(exc).__name__, exc)
    return {"error": _error_body(exc)}


def _positive(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


async def list_tickets(page: int = 1, per_page: int = 20) -> dict:
    """Browse recent support tickets, newest first, one page at a time.

    Use this to get an overview when no specific ticket ID or filter is known.
    Returns ticket summaries without descriptions. Call get_ticket for full
    detail on one ticket. per_page must be between 1 and 50.
    """
    if not _positive(page):
        return _invalid("page must be 1 or greater")
    if not _positive(per_page) or per_page > MAX_PER_PAGE:
        return _invalid(f"per_page must be between 1 and {MAX_PER_PAGE}")
    try:
        result = await get_client().list_tickets(page=page, per_page=per_page)
    except FreshdeskError as exc:
        return _failure(exc)
    return {
        "tickets": [normalize_ticket(t, include_description=False) for t in result.items],
        "page": page,
        "count": len(result.items),
        "has_more": result.has_next,
    }


async def get_ticket(ticket_id: int) -> dict:
    """Get full details of one ticket, including its description, by exact ID.

    Use this when the ticket ID is already known, for example from
    list_tickets or search_tickets results.
    """
    if not _positive(ticket_id):
        return _invalid("ticket_id must be a positive integer")
    try:
        raw = await get_client().get_ticket(ticket_id)
    except FreshdeskError as exc:
        return _failure(exc)
    return {"ticket": normalize_ticket(raw)}


async def get_ticket_context(ticket_id: int) -> dict:
    """Get one ticket together with its requester and its conversation thread.

    Use this as the first call when handling a specific ticket. The ticket and
    the conversation are fetched in parallel. If only the conversation fails,
    the ticket is still returned with a conversation_error field.
    """
    if not _positive(ticket_id):
        return _invalid("ticket_id must be a positive integer")
    client = get_client()
    ticket_result, conv_result = await asyncio.gather(
        client.get_ticket(ticket_id, include_requester=True),
        client.list_conversations(ticket_id),
        return_exceptions=True,
    )
    for result in (ticket_result, conv_result):
        if isinstance(result, BaseException) and not isinstance(result, FreshdeskError):
            raise result
    if isinstance(ticket_result, FreshdeskError):
        return _failure(ticket_result)
    requester = ticket_result.get("requester")
    context = {
        "ticket": normalize_ticket(ticket_result),
        "requester": normalize_contact(requester) if isinstance(requester, dict) else None,
    }
    if isinstance(conv_result, FreshdeskError):
        logger.warning("Conversation fetch failed for ticket %s: %s", ticket_id, conv_result)
        context["conversations"] = []
        context["conversation_error"] = _error_body(conv_result)
    else:
        context["conversations"] = [normalize_conversation(c) for c in conv_result.items]
    return context


async def search_tickets(query: str, page: int = 1) -> dict:
    """Find tickets matching a Freshdesk field filter query.

    This is a field filter, NOT keyword search. It cannot match words in
    subjects or descriptions. Supported fields include status
    (2=Open, 3=Pending, 4=Resolved, 5=Closed), priority (1=Low, 2=Medium,
    3=High, 4=Urgent), tag, and type. Combine with AND / OR and parentheses.
    Examples: "status:2", "status:2 OR status:3" (all unresolved),
    "priority:4 AND status:2", "tag:'refund'".
    Returns up to 30 ticket summaries per page, pages 1 to 10.
    """
    query = (query or "").strip()
    if not query:
        return _invalid("query must not be empty")
    if len(query) > MAX_QUERY_LENGTH:
        return _invalid(f"query must be at most {MAX_QUERY_LENGTH} characters")
    if '"' in query:
        return _invalid("query must not contain double quotes; use single quotes for strings")
    if not _positive(page) or page > MAX_SEARCH_PAGE:
        return _invalid(f"page must be between 1 and {MAX_SEARCH_PAGE}")
    try:
        raw = await get_client().search_tickets(query, page=page)
    except FreshdeskError as exc:
        return _failure(exc)
    results = raw["results"]
    total = raw.get("total") if isinstance(raw.get("total"), int) else len(results)
    return {
        "tickets": [normalize_ticket(t, include_description=False) for t in results],
        "page": page,
        "count": len(results),
        "total": total,
        "has_more": page * SEARCH_PAGE_SIZE < total and page < MAX_SEARCH_PAGE,
    }


async def list_conversations(ticket_id: int, page: int = 1) -> dict:
    """Get the replies and notes on one ticket, by ticket ID.

    Use this when the ticket description alone is not enough and you need
    the back-and-forth between the customer and support agents.
    """
    if not _positive(ticket_id):
        return _invalid("ticket_id must be a positive integer")
    if not _positive(page):
        return _invalid("page must be 1 or greater")
    try:
        result = await get_client().list_conversations(ticket_id, page=page)
    except FreshdeskError as exc:
        return _failure(exc)
    return {
        "ticket_id": ticket_id,
        "conversations": [normalize_conversation(c) for c in result.items],
        "page": page,
        "count": len(result.items),
        "has_more": result.has_next,
    }


async def get_contact(contact_id: int) -> dict:
    """Get a requester's name, email, phone and language by contact ID.

    Use the requester_id from a ticket. Returns contact details only, no
    ticket history.
    """
    if not _positive(contact_id):
        return _invalid("contact_id must be a positive integer")
    try:
        raw = await get_client().get_contact(contact_id)
    except FreshdeskError as exc:
        return _failure(exc)
    return {"contact": normalize_contact(raw)}


async def get_article(article_id: int) -> dict:
    """Get one help-centre article by ID, including its full text."""
    if not _positive(article_id):
        return _invalid("article_id must be a positive integer")
    try:
        raw = await get_client().get_article(article_id)
    except FreshdeskError as exc:
        return _failure(exc)
    return {"article": normalize_article(raw)}
