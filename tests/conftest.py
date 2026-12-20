import socket
import threading
import time

import httpx
import pytest
import uvicorn

from mock_freshdesk.app import DEFAULT_API_KEY, create_app


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="session")
def mock_url():
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("mock Freshdesk did not start")
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)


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
