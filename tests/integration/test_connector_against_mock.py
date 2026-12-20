import asyncio

import pytest

from mock_freshdesk.app import DEFAULT_API_KEY
from src.freshdesk.client import FreshdeskClient
from src.tools import tickets


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
async def connector(mock, monkeypatch, sleeps):
    async def fake_sleep(seconds):
        sleeps.append(seconds)

    client = FreshdeskClient(mock.api_url, DEFAULT_API_KEY, timeout=0.3, sleep=fake_sleep)
    monkeypatch.setattr(tickets, "get_client", lambda: client)
    yield client
    await client.aclose()


async def test_get_ticket_end_to_end(connector):
    ticket = (await tickets.get_ticket(101))["ticket"]
    assert ticket["status"] == "Open"
    assert ticket["priority"] == "High"
    assert "UTR" in ticket["description"]


async def test_hindi_ticket_end_to_end(connector):
    ticket = (await tickets.get_ticket(105))["ticket"]
    assert ticket["subject"].startswith("भुगतान")


async def test_long_description_is_truncated(connector):
    ticket = (await tickets.get_ticket(121))["ticket"]
    assert ticket["description"].endswith("... [truncated]")


async def test_list_pagination_end_to_end(connector):
    first = await tickets.list_tickets(page=1, per_page=20)
    second = await tickets.list_tickets(page=2, per_page=20)
    assert first["count"] == second["count"] == 20
    assert first["has_more"] is True
    assert {t["id"] for t in first["tickets"]}.isdisjoint(t["id"] for t in second["tickets"])


async def test_has_more_false_on_exactly_full_last_page(connector):
    assert (await tickets.list_tickets(page=2, per_page=20))["has_more"] is False


async def test_search_end_to_end(connector):
    assert (await tickets.search_tickets("priority:4 AND status:2"))["total"] == 5


async def test_not_found_end_to_end(connector):
    assert (await tickets.get_ticket(9999))["error"]["type"] == "NotFoundError"


async def test_429_retry_after_then_success(connector, mock, sleeps):
    mock.fault(path="/api/v2/tickets/101", kind="status", status=429, retry_after="1", times=2)
    assert "ticket" in await tickets.get_ticket(101)
    assert sleeps == [1.0, 1.0]
    assert len(mock.requests()) == 3


async def test_persistent_503_becomes_retryable_error(connector, mock):
    mock.fault(path="/api/v2/tickets/101", kind="status", status=503)
    error = (await tickets.get_ticket(101))["error"]
    assert error["type"] == "ServerError"
    assert error["retryable"] is True
    assert error["attempts"] == 3


async def test_malformed_json_becomes_structured_error(connector, mock):
    mock.fault(path="/api/v2/tickets/101", kind="malformed")
    error = (await tickets.get_ticket(101))["error"]
    assert error["type"] == "MalformedResponseError"
    assert error["retryable"] is False


async def test_wrong_shape_becomes_structured_error(connector, mock):
    mock.fault(path="/api/v2/tickets", kind="wrong_shape")
    assert (await tickets.list_tickets())["error"]["type"] == "UnexpectedResponseError"


async def test_timeout_is_retried(connector, mock, sleeps):
    mock.fault(path="/api/v2/tickets/101", kind="delay", delay_s=1.0, times=1)
    assert "ticket" in await tickets.get_ticket(101)
    assert len(sleeps) == 1


async def test_missing_description_has_stable_shape(connector):
    assert (await tickets.get_ticket(115))["ticket"]["description"] == ""


async def test_null_tags_become_empty_list(connector):
    assert (await tickets.get_ticket(118))["ticket"]["tags"] == []


async def test_nonstandard_dates_are_normalized(connector):
    assert (await tickets.get_ticket(124))["ticket"]["created_at"] == "2026-12-11T04:00:00Z"


async def test_dropped_fields_do_not_crash(connector, mock):
    mock.fault(path="/api/v2/tickets/101", kind="drop_fields", fields=["subject", "status", "description_text"])
    ticket = (await tickets.get_ticket(101))["ticket"]
    assert ticket["subject"] == ""
    assert "payment failed" in ticket["description"]


async def test_ticket_context_fetches_in_parallel(connector, mock):
    context = await tickets.get_ticket_context(101)
    assert context["requester"]["email"] == "ananya@chaiwalaco.in"
    assert len(context["conversations"]) == 2
    paths = sorted(r["path"] for r in mock.requests())
    assert paths == ["/api/v2/tickets/101", "/api/v2/tickets/101/conversations"]


async def test_ticket_context_partial_failure(connector, mock):
    mock.fault(path="/api/v2/tickets/101/conversations", kind="status", status=500)
    context = await tickets.get_ticket_context(101)
    assert context["ticket"]["id"] == 101
    assert context["conversation_error"]["type"] == "ServerError"


async def test_parallel_fetch_is_faster_than_sequential(connector, mock):
    mock.fault(path="/api/v2/tickets/101", kind="delay", delay_s=0.2)
    mock.fault(path="/api/v2/tickets/101/conversations", kind="delay", delay_s=0.2)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await tickets.get_ticket_context(101)
    assert loop.time() - started < 0.35


async def test_contact_and_article_end_to_end(connector):
    assert (await tickets.get_contact(1013))["contact"]["email"] is None
    assert "event ID" in (await tickets.get_article(5009))["article"]["body"]


async def test_crawl_all_articles(connector):
    assert len(await connector.iter_all_articles()) == 60


async def test_search_kb_keyword_mode(connector, monkeypatch):
    from src.tools import knowledge

    monkeypatch.setenv("KB_RETRIEVER", "keyword")

    result = await knowledge.search_kb("proof of delivery")
    assert [a["id"] for a in result["articles"]] == [5006]
    assert result["articles"][0]["rank"] == 1
    assert (await knowledge.search_kb("why is my refund late and what is ARN"))["articles"] == []


async def test_search_kb_validation(connector):
    from src.tools import knowledge

    assert (await knowledge.search_kb("  "))["error"]["type"] == "InvalidInput"
    assert (await knowledge.search_kb("refund", k=0))["error"]["type"] == "InvalidInput"


async def test_search_kb_hybrid_finds_articles_the_keyword_search_misses(connector, monkeypatch):
    from src.tools import knowledge

    monkeypatch.setenv("KB_RETRIEVER", "hybrid")
    monkeypatch.setenv("KB_EMBEDDER", "hashing")
    knowledge.reset()
    result = await knowledge.search_kb("why is my refund late and what is ARN")
    ids = [a["id"] for a in result["articles"]]
    assert result["retriever"] == "hybrid+hashing-char35-4096-chunk80"
    assert {5003, 5032} & set(ids)
    assert len(ids) == 5 and [a["rank"] for a in result["articles"]] == [1, 2, 3, 4, 5]
    knowledge.reset()


async def test_search_kb_index_is_built_once_per_client(connector, mock, monkeypatch):
    from src.tools import knowledge

    monkeypatch.setenv("KB_RETRIEVER", "bm25")
    knowledge.reset()
    await knowledge.search_kb("refund timeline")
    crawl_requests = len(mock.requests())
    await knowledge.search_kb("chargeback")
    assert len(mock.requests()) == crawl_requests
    assert crawl_requests > 5
    knowledge.reset()


async def test_search_kb_reports_embedder_failure(connector, monkeypatch):
    from src.tools import knowledge

    monkeypatch.setenv("KB_RETRIEVER", "vector")
    monkeypatch.setenv("KB_EMBEDDER", "ollama:nonexistent")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    knowledge.reset()
    error = (await knowledge.search_kb("refund"))["error"]
    assert error["type"] == "RetrieverError"
    knowledge.reset()


async def test_search_kb_crawl_failure_is_structured(connector, mock, monkeypatch):
    from src.tools import knowledge

    monkeypatch.setenv("KB_RETRIEVER", "bm25")
    knowledge.reset()
    mock.fault(path="/api/v2/solutions/categories", kind="status", status=503)
    error = (await knowledge.search_kb("refund"))["error"]
    assert error["type"] == "ServerError" and error["retryable"] is True
    knowledge.reset()
