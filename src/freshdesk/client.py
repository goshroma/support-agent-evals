import asyncio
import logging
import os
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx
from dotenv import load_dotenv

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

logger = logging.getLogger("freshdesk")


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2
    base_backoff: float = 0.5
    max_wait: float = 30.0
    deadline: float = 20.0

    @classmethod
    def from_env(cls) -> "RetryPolicy":
        return cls(
            max_retries=int(os.getenv("FRESHDESK_MAX_RETRIES", cls.max_retries)),
            base_backoff=float(os.getenv("FRESHDESK_BASE_BACKOFF", cls.base_backoff)),
            max_wait=float(os.getenv("FRESHDESK_MAX_WAIT", cls.max_wait)),
            deadline=float(os.getenv("FRESHDESK_DEADLINE", cls.deadline)),
        )


@dataclass
class Page:
    items: list[dict]
    has_next: bool


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    now = now or datetime.now(UTC)
    return max(0.0, (when - now).total_seconds())


def backoff_delay(attempt: int, policy: RetryPolicy, rng: Callable[[], float]) -> float:
    ceiling = min(policy.base_backoff * 2**attempt, policy.max_wait)
    return ceiling / 2 + rng() * ceiling / 2


STATUS_ERRORS = {
    400: (InvalidRequestError, "Freshdesk rejected the request as invalid"),
    401: (AuthenticationError, "Freshdesk authentication failed"),
    403: (AuthenticationError, "Freshdesk denied permission for this resource"),
    404: (NotFoundError, "Freshdesk resource not found"),
}


class FreshdeskClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 10.0,
        policy: RetryPolicy | None = None,
        max_concurrency: int = 4,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if not base_url or not api_key:
            raise FreshdeskError("Freshdesk base URL and API key must be set")
        self.policy = policy or RetryPolicy()
        self._sleep = sleep
        self._rng = rng
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            auth=(api_key, "X"),
            timeout=httpx.Timeout(timeout),
            transport=transport,
        )

    @classmethod
    def from_env(cls) -> "FreshdeskClient":
        load_dotenv()
        base_url = os.getenv("FRESHDESK_BASE_URL")
        domain = os.getenv("FRESHDESK_DOMAIN", "")
        if not base_url and domain:
            base_url = f"https://{domain}/api/v2"
        return cls(
            base_url or "",
            os.getenv("FRESHDESK_API_KEY", ""),
            timeout=float(os.getenv("FRESHDESK_TIMEOUT", "10")),
            policy=RetryPolicy.from_env(),
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "FreshdeskClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def _send(self, path: str, params: dict | None) -> httpx.Response:
        async with self._semaphore:
            return await self._http.get(path, params=params)

    async def _request(self, path: str, params: dict | None = None) -> httpx.Response:
        started = time.monotonic()
        attempt = 0
        while True:
            attempt += 1
            retry_after = None
            try:
                response = await self._send(path, params)
            except httpx.TimeoutException:
                error = FreshdeskTimeoutError("Freshdesk request timed out")
            except httpx.TransportError:
                error = FreshdeskConnectionError("Could not connect to Freshdesk")
            else:
                status = response.status_code
                if status == 200:
                    return response
                if status == 429:
                    error = RateLimitError("Freshdesk rate limit exceeded", status)
                    retry_after = parse_retry_after(response.headers.get("Retry-After"))
                elif status >= 500:
                    error = ServerError(f"Freshdesk server error {status}", status)
                elif status in STATUS_ERRORS:
                    kind, message = STATUS_ERRORS[status]
                    raise kind(message, status)
                else:
                    raise FreshdeskError(f"Freshdesk returned unexpected status {status}", status)

            retries_used = attempt - 1
            if retries_used >= self.policy.max_retries:
                error.attempts = attempt
                raise error
            wait = retry_after if retry_after is not None else backoff_delay(retries_used, self.policy, self._rng)
            wait = min(wait, self.policy.max_wait)
            elapsed = time.monotonic() - started
            if elapsed + wait > self.policy.deadline:
                logger.warning("GET %s: %s, retry skipped, deadline %.1fs", path, error, self.policy.deadline)
                error.attempts = attempt
                raise error
            logger.warning(
                "GET %s: %s, retry %d of %d in %.2fs",
                path,
                error,
                retries_used + 1,
                self.policy.max_retries,
                wait,
            )
            await self._sleep(wait)

    async def _json(self, path: str, params: dict | None, expect: type) -> tuple[object, httpx.Response]:
        response = await self._request(path, params)
        try:
            payload = response.json()
        except ValueError as exc:
            raise MalformedResponseError("Freshdesk returned a body that is not valid JSON", 200) from exc
        if not isinstance(payload, expect):
            raise UnexpectedResponseError(
                f"Freshdesk returned {type(payload).__name__}, expected {expect.__name__}", 200
            )
        if expect is list and not all(isinstance(item, dict) for item in payload):
            raise UnexpectedResponseError("Freshdesk returned a list with non-object items", 200)
        return payload, response

    async def _page(self, path: str, params: dict) -> Page:
        items, response = await self._json(path, params, list)
        return Page(items=items, has_next="next" in response.links)

    async def get_ticket(self, ticket_id: int, include_requester: bool = False) -> dict:
        params = {"include": "requester"} if include_requester else None
        payload, _ = await self._json(f"/tickets/{ticket_id}", params, dict)
        return payload

    async def list_tickets(self, page: int = 1, per_page: int = 20) -> Page:
        return await self._page("/tickets", {"page": page, "per_page": per_page})

    async def search_tickets(self, query: str, page: int = 1) -> dict:
        payload, _ = await self._json("/search/tickets", {"query": f'"{query}"', "page": page}, dict)
        results = payload.get("results")
        if not isinstance(results, list) or not all(isinstance(r, dict) for r in results):
            raise UnexpectedResponseError("Freshdesk search response has no results list", 200)
        return payload

    async def list_conversations(self, ticket_id: int, page: int = 1) -> Page:
        return await self._page(f"/tickets/{ticket_id}/conversations", {"page": page})

    async def get_contact(self, contact_id: int) -> dict:
        payload, _ = await self._json(f"/contacts/{contact_id}", None, dict)
        return payload

    async def get_article(self, article_id: int) -> dict:
        payload, _ = await self._json(f"/solutions/articles/{article_id}", None, dict)
        return payload

    async def search_solutions(self, term: str) -> list[dict]:
        payload, _ = await self._json("/search/solutions", {"term": term}, list)
        return payload

    async def list_categories(self) -> list[dict]:
        payload, _ = await self._json("/solutions/categories", None, list)
        return payload

    async def list_folders(self, category_id: int) -> list[dict]:
        payload, _ = await self._json(f"/solutions/categories/{category_id}/folders", None, list)
        return payload

    async def list_folder_articles(self, folder_id: int, page: int = 1) -> Page:
        return await self._page(f"/solutions/folders/{folder_id}/articles", {"page": page, "per_page": 100})

    async def iter_all_articles(self) -> list[dict]:
        articles = []
        for category in await self.list_categories():
            for folder in await self.list_folders(category["id"]):
                page = 1
                while True:
                    result = await self.list_folder_articles(folder["id"], page)
                    articles.extend(result.items)
                    if not result.has_next:
                        break
                    page += 1
        return articles
