import pytest

from src.freshdesk.models import (
    normalize_article,
    normalize_contact,
    normalize_ticket,
    normalize_timestamp,
    strip_html,
)


def test_ticket_with_everything_missing_has_stable_shape():
    ticket = normalize_ticket({"id": 1})
    assert ticket == {
        "id": 1,
        "subject": "",
        "status": "Other (None)",
        "priority": "Other (None)",
        "type": None,
        "tags": [],
        "requester_id": None,
        "custom_fields": {},
        "created_at": None,
        "updated_at": None,
        "description": "",
    }


def test_null_tags_and_custom_fields_become_empty():
    ticket = normalize_ticket({"id": 1, "tags": None, "custom_fields": None})
    assert ticket["tags"] == [] and ticket["custom_fields"] == {}


def test_description_falls_back_to_stripped_html():
    ticket = normalize_ticket({"id": 1, "description": "<p>Hi <b>there</b></p><script>x()</script>"})
    assert ticket["description"] == "Hi there"


def test_description_text_preferred_over_html():
    ticket = normalize_ticket({"id": 1, "description": "<p>html</p>", "description_text": "plain"})
    assert ticket["description"] == "plain"


def test_long_description_truncated():
    ticket = normalize_ticket({"id": 1, "description_text": "x" * 2500})
    assert ticket["description"].endswith("... [truncated]")
    assert len(ticket["description"]) == 2000 + len("... [truncated]")


def test_unicode_preserved():
    ticket = normalize_ticket({"id": 1, "subject": "रिफंड 🙏", "description_text": "paisa nahi aaya"})
    assert ticket["subject"] == "रिफंड 🙏"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2026-12-10T14:03:00Z", "2026-12-10T14:03:00Z"),
        ("2026-12-10 14:03:00", "2026-12-10T14:03:00Z"),
        ("2026-12-11T09:30:00+05:30", "2026-12-11T04:00:00Z"),
        ("10/12/2026", None),
        ("", None),
        (None, None),
        (1734000000, None),
    ],
)
def test_timestamps_normalized_to_utc(raw, expected):
    assert normalize_timestamp(raw) == expected


def test_strip_html_keeps_table_rows_readable():
    text = strip_html("<table><tr><td>order_R1</td><td>₹500</td></tr></table>")
    assert text == "order_R1 ₹500"


def test_contact_phone_falls_back_to_mobile():
    assert normalize_contact({"id": 1, "phone": None, "mobile": "+91 9"})["phone"] == "+91 9"


def test_article_body_from_html():
    article = normalize_article({"id": 5, "title": "T", "description": "<p>Body</p>", "tags": None})
    assert article["body"] == "Body" and article["tags"] == []
