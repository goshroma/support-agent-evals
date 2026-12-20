import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "mock_freshdesk.app:app",
        host=os.getenv("MOCK_HOST", "127.0.0.1"),
        port=int(os.getenv("MOCK_PORT", "8000")),
    )
