import pytest

from src.freshdesk.client import Page
from src.freshdesk.exceptions import NotFoundError, ServerError
from src.tools import tickets

RAW_TICKET = {
    "id": 4,
    "subject": "UPI payment failed",
    "status": 2,
    "priority": 3,
    "description_text": "Amount deducted",
    "requester_id": 7,
    "cc_emails": ["hidden@example.com"],
}


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.fail_conversations = False

    async def list_tickets(self, page, per_page):
        self.calls += 1
        return Page(items=[RAW_TICKET] * per_page, has_next=page < 2)

    async def get_ticket(self, ticket_id, include_requester=False):
        self.calls += 1
        if ticket_id == 404:
            raise NotFoundError("Freshdesk resource not found", 404)
        if include_requester:
            return {**RAW_TICKET, "requester": {"id": 7, "name": "Asha", "email": "a@x.in"}}
        return RAW_TICKET

    async def search_tickets(self, query, page):
        self.calls += 1
        return {"results": [], "total": 0}

    async def list_conversations(self, ticket_id, page=1):
        self.calls += 1
        if self.fail_conversations:
            raise ServerError("Freshdesk server error 503", 503, attempts=3)
        return Page(items=[{"id": 9, "body_text": "We are checking", "incoming": False}], has_next=False)

    async def get_contact(self, contact_id):
        self.calls += 1
        return {"id": contact_id, "name": "Asha", "mobile": "+91 1"}

    async def get_article(self, article_id):
        self.calls += 1
        return {"id": article_id, "title": "Refunds", "description": "<p>5-7 days</p>"}


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(tickets, "get_client", lambda: client)
    return client


async def test_get_ticket_is_normalized(fake):
    ticket = (await tickets.get_ticket(4))["ticket"]
    assert ticket["status"] == "Open"
    assert ticket["priority"] == "High"
    assert ticket["description"] == "Amount deducted"
    assert "cc_emails" not in ticket


async def test_get_ticket_not_found_returns_safe_error(fake):
    error = (await tickets.get_ticket(404))["error"]
    assert error["type"] == "NotFoundError"
    assert error["retryable"] is False
    assert error["status"] == 404


async def test_list_tickets_reports_has_more_from_client(fake):
    first = await tickets.list_tickets(page=1, per_page=2)
    last = await tickets.list_tickets(page=2, per_page=2)
    assert first["count"] == 2 and first["has_more"] is True
    assert last["has_more"] is False
    assert "description" not in first["tickets"][0]


async def test_search_empty_results(fake):
    result = await tickets.search_tickets("status:5")
    assert result == {"tickets": [], "page": 1, "count": 0, "total": 0, "has_more": False}


async def test_list_conversations_is_normalized(fake):
    result = await tickets.list_conversations(4)
    assert result["conversations"][0]["body"] == "We are checking"
    assert result["conversations"][0]["from_customer"] is False


async def test_ticket_context_combines_ticket_requester_and_thread(fake):
    context = await tickets.get_ticket_context(4)
    assert context["ticket"]["id"] == 4
    assert context["requester"]["name"] == "Asha"
    assert len(context["conversations"]) == 1
    assert "conversation_error" not in context


async def test_ticket_context_survives_conversation_failure(fake):
    fake.fail_conversations = True
    context = await tickets.get_ticket_context(4)
    assert context["ticket"]["id"] == 4
    assert context["conversations"] == []
    assert context["conversation_error"]["retryable"] is True
    assert context["conversation_error"]["attempts"] == 3


async def test_ticket_context_fails_when_ticket_fails(fake):
    assert (await tickets.get_ticket_context(404))["error"]["type"] == "NotFoundError"


async def test_contact_and_article(fake):
    assert (await tickets.get_contact(7))["contact"]["phone"] == "+91 1"
    assert (await tickets.get_article(5))["article"]["body"] == "5-7 days"


@pytest.mark.parametrize(
    "call",
    [
        lambda: tickets.get_ticket(0),
        lambda: tickets.get_ticket(True),
        lambda: tickets.get_ticket_context(-1),
        lambda: tickets.list_tickets(page=0),
        lambda: tickets.list_tickets(per_page=500),
        lambda: tickets.search_tickets("   "),
        lambda: tickets.search_tickets('status:2" OR "x'),
        lambda: tickets.search_tickets("status:2", page=11),
        lambda: tickets.list_conversations(-1),
        lambda: tickets.get_contact(0),
        lambda: tickets.get_article(0),
    ],
)
async def test_invalid_input_never_reaches_freshdesk(fake, call):
    assert (await call())["error"]["type"] == "InvalidInput"
    assert fake.calls == 0
