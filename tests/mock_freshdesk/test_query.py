import pytest

from mock_freshdesk.query import QueryError, compile_query

TICKETS = [
    {"id": 1, "status": 2, "priority": 4, "type": "Refund", "tags": ["refund"], "created_at": "2026-12-10T10:00:00Z"},
    {"id": 2, "status": 3, "priority": 4, "type": "Incident", "tags": None, "created_at": "2026-12-12 09:00:00"},
    {"id": 3, "status": 2, "priority": 1, "type": None, "tags": ["upi"], "created_at": "2026-12-14T09:30:00+05:30"},
    {"id": 4, "status": 5, "priority": 2, "type": "Refund", "tags": [], "custom_fields": {"cf_category": "refunds"}},
]


def ids(query: str) -> list[int]:
    predicate = compile_query(query)
    return [t["id"] for t in TICKETS if predicate(t)]


@pytest.mark.parametrize(
    "query, expected",
    [
        ("status:2", [1, 3]),
        ("status:2 OR status:3", [1, 2, 3]),
        ("priority:4 AND status:2", [1]),
        ("status:3 OR status:2 AND priority:1", [2, 3]),
        ("(status:3 OR status:2) AND priority:4", [1, 2]),
        ("tag:'refund'", [1]),
        ("type:'Refund'", [1, 4]),
        ("type:null", [3]),
        ("cf_category:'refunds'", [4]),
        ("created_at:>'2026-12-12'", [2, 3]),
        ("created_at:<'2026-12-11' AND status:2", [1]),
        ("status:9", []),
    ],
)
def test_queries(query, expected):
    assert ids(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "",
        "status:",
        "status:'2'",
        "colour:'red'",
        "(status:2",
        "status:2 AND",
        "status:2 status:3",
        "status:>2",
        "created_at:'2026-12-01'",
        "created_at:>'yesterday'",
        "tag:5",
    ],
)
def test_invalid_queries_raise(query):
    with pytest.raises(QueryError):
        compile_query(query)
