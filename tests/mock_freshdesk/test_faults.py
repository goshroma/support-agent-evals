import json

import httpx
import pytest


def test_status_fault_with_retry_after_then_recovers(mock):
    mock.fault(path="/api/v2/tickets/101", kind="status", status=429, retry_after="2", times=2)
    first, second, third = (mock.get("/tickets/101") for _ in range(3))
    assert [first.status_code, second.status_code, third.status_code] == [429, 429, 200]
    assert first.headers["retry-after"] == "2"
    assert [r["fault"] for r in mock.requests()] == ["status", "status", None]


def test_skip_lets_early_calls_through(mock):
    mock.fault(path="/api/v2/tickets/*", kind="status", status=503, skip=1, times=1)
    codes = [mock.get("/tickets/101").status_code for _ in range(3)]
    assert codes == [200, 503, 200]


def test_glob_only_matches_its_path(mock):
    mock.fault(path="/api/v2/contacts/*", kind="status", status=500)
    assert mock.get("/tickets/101").status_code == 200
    assert mock.get("/contacts/1001").status_code == 500


def test_delay_exceeds_client_timeout(mock):
    mock.fault(path="/api/v2/tickets/101", kind="delay", delay_s=0.5, times=1)
    with pytest.raises(httpx.ReadTimeout):
        mock.get("/tickets/101", timeout=0.1)
    assert mock.get("/tickets/101", timeout=1).status_code == 200


def test_malformed_body_is_invalid_json(mock):
    mock.fault(path="/api/v2/tickets/101", kind="malformed")
    response = mock.get("/tickets/101")
    assert response.status_code == 200
    with pytest.raises(json.JSONDecodeError):
        json.loads(response.content)


def test_wrong_shape_wraps_list(mock):
    mock.fault(path="/api/v2/tickets", kind="wrong_shape")
    body = mock.get("/tickets").json()
    assert isinstance(body, dict) and isinstance(body["data"], list)


def test_drop_fields_on_list_and_search(mock):
    mock.fault(path="/api/v2/tickets", kind="drop_fields", fields=["subject", "status"])
    mock.fault(path="/api/v2/search/tickets", kind="drop_fields", fields=["priority"])
    assert all("subject" not in t and "status" not in t for t in mock.get("/tickets").json())
    results = mock.get("/search/tickets", params={"query": '"status:2"'}).json()["results"]
    assert results and all("priority" not in t for t in results)


def test_empty_fault(mock):
    mock.fault(path="/api/v2/search/tickets", kind="empty")
    assert mock.get("/search/tickets", params={"query": '"status:2"'}).json() == {"results": [], "total": 0}


def test_body_faults_leave_errors_alone(mock):
    mock.fault(path="/api/v2/tickets/*", kind="malformed")
    response = mock.get("/tickets/9999")
    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_reset_clears_rules_and_log(mock):
    mock.fault(path="/api/v2/tickets/101", kind="status", status=500)
    mock.get("/tickets/101")
    mock.reset()
    assert mock.get("/tickets/101").status_code == 200
    assert len(mock.requests()) == 1


def test_bad_fault_kind_is_rejected(mock):
    response = mock.http.post("/__mock/faults", json={"rules": [{"path": "/x", "kind": "explode"}]})
    assert response.status_code == 400
