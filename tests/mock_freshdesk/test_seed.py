import re

import pytest

from mock_freshdesk.seed import html_to_text, load_store


@pytest.fixture(scope="module")
def store():
    return load_store()


def test_sizes(store):
    assert len(store.tickets) == 56
    assert len(store.contacts) == 15
    assert len(store.articles) == 60


def test_requesters_exist_or_are_null(store):
    for ticket in store.tickets.values():
        rid = ticket["requester_id"]
        assert rid is None or rid in store.contacts


def test_conversations_belong_to_known_tickets(store):
    for ticket_id, items in store.conversations.items():
        assert ticket_id in store.tickets
        assert all(c["ticket_id"] == ticket_id for c in items)


def test_articles_reference_folders_and_categories(store):
    for article in store.articles.values():
        folder = store.folders[article["folder_id"]]
        assert article["category_id"] == folder["category_id"]


def test_load_is_deterministic():
    assert load_store().tickets == load_store().tickets


def test_messy_cases_are_present(store):
    t = store.tickets
    assert "description" not in t[115]
    assert t[116]["requester_id"] is None
    assert "custom_fields" not in t[117]
    assert t[118]["tags"] is None
    assert "<table>" in t[119]["description"]
    assert len(t[121]["description_text"]) > 2000
    assert not t[123]["created_at"].endswith("Z")
    assert t[124]["created_at"].endswith("+05:30")
    assert re.search(r"[\u0900-\u097F]", t[105]["subject"])
    assert "nahi" in t[106]["description_text"]
    assert t[139]["spam"] is True


def test_html_to_text_drops_scripts_and_keeps_structure():
    text = html_to_text("<div><p>Hello <b>there</b></p><script>alert(1)</script><p>₹500</p></div>")
    assert text == "Hello there\n₹500"


def test_html_to_text_handles_none():
    assert html_to_text(None) is None
