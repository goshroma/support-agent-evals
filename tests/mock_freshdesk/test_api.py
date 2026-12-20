import re

import httpx
import pytest


def test_missing_auth_is_rejected(mock):
    response = httpx.get(f"{mock.api_url}/tickets/101")
    assert response.status_code == 401
    assert response.json()["code"] == "invalid_credentials"


def test_wrong_key_is_rejected(mock):
    response = httpx.get(f"{mock.api_url}/tickets/101", auth=("wrong", "X"))
    assert response.status_code == 401


def test_writes_are_refused(mock):
    assert mock.http.post("/api/v2/tickets", json={"subject": "x"}).status_code == 405


def test_list_hides_descriptions_and_is_newest_first(mock):
    tickets = mock.get("/tickets", params={"per_page": 100}).json()
    assert len(tickets) == 40
    assert all("description" not in t for t in tickets)
    assert tickets[0]["id"] == 132


def test_list_pagination_link_header(mock):
    first = mock.get("/tickets", params={"per_page": 15})
    match = re.match(r'<(.+)>; rel="next"', first.headers["link"])
    second = mock.http.get(match.group(1))
    third = mock.get("/tickets", params={"page": 3, "per_page": 15})
    assert "page=2" in match.group(1)
    assert len(first.json()) == len(second.json()) == 15
    assert len(third.json()) == 10
    assert "link" not in third.headers
    ids = [t["id"] for t in first.json() + second.json() + third.json()]
    assert len(set(ids)) == 40


def test_page_past_the_end_is_empty(mock):
    response = mock.get("/tickets", params={"page": 99})
    assert response.status_code == 200
    assert response.json() == []


@pytest.mark.parametrize("params", [{"per_page": 0}, {"per_page": 101}, {"page": 0}, {"page": "two"}])
def test_bad_pagination_returns_freshdesk_style_400(mock, params):
    response = mock.get("/tickets", params=params)
    assert response.status_code == 400
    assert response.json()["description"] == "Validation failed"


def test_get_ticket_has_html_and_text(mock):
    ticket = mock.get("/tickets/101").json()
    assert "<b>payment failed</b>" in ticket["description"]
    assert "UTR: 4321 8765 1122" in ticket["description_text"]


def test_get_ticket_include_requester(mock):
    ticket = mock.get("/tickets/101", params={"include": "requester"}).json()
    assert ticket["requester"]["email"] == "ananya@chaiwalaco.in"
    assert mock.get("/tickets/116", params={"include": "requester"}).json()["requester"] is None
    assert mock.get("/tickets/101", params={"include": "stats"}).status_code == 400


def test_unknown_ticket_is_404(mock):
    assert mock.get("/tickets/9999").status_code == 404


def test_hindi_round_trips_intact(mock):
    ticket = mock.get("/tickets/105").json()
    assert ticket["subject"] == "भुगतान फेल हो गया लेकिन पैसे कट गए"


def test_conversations(mock):
    convs = mock.get("/tickets/101/conversations").json()
    assert [c["incoming"] for c in convs] == [False, True]
    assert mock.get("/tickets/103/conversations").json() == []
    assert mock.get("/tickets/9999/conversations").status_code == 404


def test_contact(mock):
    assert mock.get("/contacts/1013").json()["email"] is None
    assert mock.get("/contacts/42").status_code == 404


def test_search_tickets(mock):
    body = mock.get("/search/tickets", params={"query": '"priority:4 AND status:2"'}).json()
    assert body["total"] == len(body["results"]) == 5
    assert all(t["priority"] == 4 and t["status"] == 2 for t in body["results"])


def test_search_empty_result(mock):
    assert mock.get("/search/tickets", params={"query": "\"tag:'nothing'\""}).json() == {"results": [], "total": 0}


@pytest.mark.parametrize(
    "params",
    [{}, {"query": "status:2"}, {"query": '"colour:2"'}, {"query": '"status:2"', "page": 11}],
)
def test_search_validation(mock, params):
    assert mock.get("/search/tickets", params=params).status_code == 400


def test_solutions_can_be_crawled(mock):
    articles = []
    for category in mock.get("/solutions/categories").json():
        for folder in mock.get(f"/solutions/categories/{category['id']}/folders").json():
            articles += mock.get(f"/solutions/folders/{folder['id']}/articles").json()
    assert len(articles) == 18
    article = mock.get("/solutions/articles/5009").json()
    assert "event ID" in article["description_text"]


def test_solution_search(mock):
    titles = [a["title"] for a in mock.get("/search/solutions", params={"term": "proof of delivery"}).json()]
    assert titles == ["Contesting a chargeback"]
    assert mock.get("/search/solutions", params={"term": "  "}).status_code == 400
