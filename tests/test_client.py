import asyncio
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest
import respx

from src.freshdesk.client import FreshdeskClient, RetryPolicy, backoff_delay, parse_retry_after
from src.freshdesk.exceptions import (
    AuthenticationError,
    FreshdeskConnectionError,
    FreshdeskError,
    FreshdeskTimeoutError,
    InvalidRequestError,
    MalformedResponseError,
    NotFoundError,
    RateLimitError,
    ServerError,
    UnexpectedResponseError,
)

BASE = "https://test.freshdesk.com/api/v2"


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
async def make_client(sleeps):
    clients = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    def factory(**kwargs):
        kwargs.setdefault("sleep", fake_sleep)
        kwargs.setdefault("rng", lambda: 0.5)
        client = FreshdeskClient(BASE, "fake-key", **kwargs)
        clients.append(client)
        return client

    yield factory
    for client in clients:
        await client.aclose()


@pytest.fixture
def client(make_client):
    return make_client()


@pytest.fixture
def api():
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        yield router


def test_missing_credentials_rejected():
    with pytest.raises(FreshdeskError):
        FreshdeskClient("", "")


async def test_get_ticket_sends_basic_auth(client, api):
    route = api.get("/tickets/4").respond(200, json={"id": 4})
    assert await client.get_ticket(4) == {"id": 4}
    assert route.calls[0].request.headers["Authorization"].startswith("Basic ")


async def test_get_ticket_can_include_requester(client, api):
    route = api.get("/tickets/4").respond(200, json={"id": 4})
    await client.get_ticket(4, include_requester=True)
    assert route.calls[0].request.url.params["include"] == "requester"


async def test_list_tickets_pagination_uses_link_header(client, api):
    api.get("/tickets", params={"page": "1"}).respond(
        200, json=[{"id": 1}], headers={"Link": f'<{BASE}/tickets?page=2>; rel="next"'}
    )
    api.get("/tickets", params={"page": "2"}).respond(200, json=[{"id": 2}])
    first = await client.list_tickets(page=1, per_page=1)
    last = await client.list_tickets(page=2, per_page=1)
    assert first.items == [{"id": 1}] and first.has_next is True
    assert last.has_next is False


async def test_list_tickets_empty(client, api):
    api.get("/tickets").respond(200, json=[])
    page = await client.list_tickets()
    assert page.items == [] and page.has_next is False


async def test_search_wraps_query_in_quotes(client, api):
    route = api.get("/search/tickets").respond(200, json={"results": [{"id": 4}], "total": 1})
    assert (await client.search_tickets("status:2"))["total"] == 1
    assert route.calls[0].request.url.params["query"] == '"status:2"'


@pytest.mark.parametrize(
    "status, expected",
    [(400, InvalidRequestError), (401, AuthenticationError), (403, AuthenticationError), (404, NotFoundError)],
)
async def test_client_errors_are_mapped_without_retry(client, api, sleeps, status, expected):
    route = api.get("/tickets/4").respond(status, json={})
    with pytest.raises(expected) as info:
        await client.get_ticket(4)
    assert route.call_count == 1
    assert sleeps == []
    assert info.value.retryable is False
    assert info.value.status == status


async def test_unexpected_status_is_not_retried(client, api, sleeps):
    api.get("/tickets/4").respond(418)
    with pytest.raises(FreshdeskError):
        await client.get_ticket(4)
    assert sleeps == []


async def test_429_honours_retry_after_seconds(client, api, sleeps):
    api.get("/tickets/4").mock(
        side_effect=[httpx.Response(429, headers={"Retry-After": "2"}), httpx.Response(200, json={"id": 4})]
    )
    assert await client.get_ticket(4) == {"id": 4}
    assert sleeps == [2.0]


async def test_429_honours_retry_after_http_date(client, api, sleeps):
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=3), usegmt=True)
    api.get("/tickets/4").mock(
        side_effect=[httpx.Response(429, headers={"Retry-After": when}), httpx.Response(200, json={"id": 4})]
    )
    await client.get_ticket(4)
    assert 1.0 < sleeps[0] <= 3.0


async def test_429_without_header_backs_off_then_gives_up(client, api, sleeps):
    route = api.get("/tickets/4").respond(429)
    with pytest.raises(RateLimitError) as info:
        await client.get_ticket(4)
    assert route.call_count == 3
    assert sleeps == [0.375, 0.75]
    assert info.value.attempts == 3
    assert info.value.retryable is True


async def test_persistent_5xx_fails_after_bounded_retries(client, api):
    route = api.get("/tickets/4").respond(503)
    with pytest.raises(ServerError):
        await client.get_ticket(4)
    assert route.call_count == 3


async def test_timeout_is_retried(client, api, sleeps):
    api.get("/tickets/4").mock(side_effect=[httpx.ReadTimeout("slow"), httpx.Response(200, json={"id": 4})])
    assert await client.get_ticket(4) == {"id": 4}
    assert len(sleeps) == 1


async def test_persistent_timeout_raises_timeout_error(client, api):
    api.get("/tickets/4").mock(side_effect=httpx.ConnectTimeout("slow"))
    with pytest.raises(FreshdeskTimeoutError):
        await client.get_ticket(4)


async def test_connection_error_is_retried_then_raised(client, api):
    route = api.get("/tickets/4").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(FreshdeskConnectionError):
        await client.get_ticket(4)
    assert route.call_count == 3


async def test_zero_retries_policy(make_client, api, sleeps):
    client = make_client(policy=RetryPolicy(max_retries=0))
    route = api.get("/tickets/4").respond(503)
    with pytest.raises(ServerError):
        await client.get_ticket(4)
    assert route.call_count == 1 and sleeps == []


async def test_deadline_stops_retry_that_would_overrun(make_client, api, sleeps):
    client = make_client(policy=RetryPolicy(deadline=1.0))
    route = api.get("/tickets/4").respond(429, headers={"Retry-After": "5"})
    with pytest.raises(RateLimitError) as info:
        await client.get_ticket(4)
    assert route.call_count == 1 and sleeps == []
    assert info.value.attempts == 1


async def test_retry_after_is_capped(make_client, api, sleeps):
    client = make_client(policy=RetryPolicy(max_wait=4.0, deadline=60.0))
    api.get("/tickets/4").mock(
        side_effect=[httpx.Response(429, headers={"Retry-After": "120"}), httpx.Response(200, json={"id": 4})]
    )
    await client.get_ticket(4)
    assert sleeps == [4.0]


async def test_malformed_json_is_not_retried(client, api, sleeps):
    route = api.get("/tickets/4").respond(200, content=b'{"id": 4, "subj')
    with pytest.raises(MalformedResponseError):
        await client.get_ticket(4)
    assert route.call_count == 1 and sleeps == []


@pytest.mark.parametrize("body", [{"data": []}, ["not-an-object"], "just a string"])
async def test_list_endpoint_rejects_wrong_shape(client, api, body):
    api.get("/tickets").respond(200, json=body)
    with pytest.raises(UnexpectedResponseError):
        await client.list_tickets()


async def test_object_endpoint_rejects_list(client, api):
    api.get("/tickets/4").respond(200, json=[{"id": 4}])
    with pytest.raises(UnexpectedResponseError):
        await client.get_ticket(4)


async def test_search_without_results_list_is_rejected(client, api):
    api.get("/search/tickets").respond(200, json={"total": 3})
    with pytest.raises(UnexpectedResponseError):
        await client.search_tickets("status:2")


async def test_error_message_never_contains_api_key(client, api):
    api.get("/tickets/4").respond(401, json={})
    with pytest.raises(AuthenticationError) as info:
        await client.get_ticket(4)
    assert "fake-key" not in str(info.value)


async def test_concurrency_is_bounded():
    in_flight = 0
    peak = 0

    async def handler(request):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return httpx.Response(200, json={"id": 1})

    async with FreshdeskClient(BASE, "k", max_concurrency=2, transport=httpx.MockTransport(handler)) as client:
        await asyncio.gather(*(client.get_ticket(i) for i in range(1, 7)))
    assert peak == 2


async def test_iter_all_articles_walks_categories_folders_and_pages(client, api):
    api.get("/solutions/categories").respond(200, json=[{"id": 1}, {"id": 2}])
    api.get("/solutions/categories/1/folders").respond(200, json=[{"id": 11}])
    api.get("/solutions/categories/2/folders").respond(200, json=[])
    api.get("/solutions/folders/11/articles", params={"page": "1"}).respond(
        200, json=[{"id": 1}], headers={"Link": f'<{BASE}/x?page=2>; rel="next"'}
    )
    api.get("/solutions/folders/11/articles", params={"page": "2"}).respond(200, json=[{"id": 2}])
    assert [a["id"] for a in await client.iter_all_articles()] == [1, 2]


def test_parse_retry_after():
    now = datetime(2026, 12, 20, tzinfo=UTC)
    assert parse_retry_after("7") == 7.0
    assert parse_retry_after(format_datetime(now + timedelta(seconds=10), usegmt=True), now) == 10.0
    assert parse_retry_after(format_datetime(now - timedelta(seconds=10), usegmt=True), now) == 0.0
    assert parse_retry_after("soon") is None
    assert parse_retry_after(None) is None


def test_backoff_has_jitter_within_bounds():
    policy = RetryPolicy(base_backoff=1.0, max_wait=5.0)
    assert backoff_delay(1, policy, lambda: 0.0) == 1.0
    assert backoff_delay(1, policy, lambda: 1.0) == 2.0
    assert backoff_delay(10, policy, lambda: 1.0) == 5.0
