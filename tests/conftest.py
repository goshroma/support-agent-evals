import httpx
import pytest

from mock_freshdesk.app import DEFAULT_API_KEY
from mock_freshdesk.server import running_mock


@pytest.fixture(scope="session")
def mock_url():
    with running_mock() as url:
        yield url


class MockFreshdesk:
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.api_url = f"{base_url}/api/v2"
        self.http = httpx.Client(base_url=base_url, auth=(DEFAULT_API_KEY, "X"), timeout=5)

    def get(self, path: str, **kwargs) -> httpx.Response:
        return self.http.get(f"/api/v2{path}", **kwargs)

    def fault(self, **rule) -> None:
        self.http.post("/__mock/faults", json={"rules": [rule]}).raise_for_status()

    def requests(self) -> list[dict]:
        return self.http.get("/__mock/requests").json()

    def reset(self) -> None:
        self.http.delete("/__mock/faults").raise_for_status()


@pytest.fixture
def mock(mock_url):
    fd = MockFreshdesk(mock_url)
    fd.reset()
    yield fd
    fd.reset()
    fd.http.close()
