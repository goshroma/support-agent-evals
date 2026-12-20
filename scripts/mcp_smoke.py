import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

params = StdioServerParameters(
    command=sys.executable,
    args=["-m", "src.server"],
    env={"FRESHDESK_BASE_URL": "http://127.0.0.1:8000/api/v2", "FRESHDESK_API_KEY": "mock-api-key", "PYTHONPATH": "."},
)


async def main():
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        res = await s.call_tool("get_ticket_context", {"ticket_id": 126})
        data = json.loads(res.content[0].text)
        print(data["ticket"]["subject"], "|", data["requester"]["name"], "|", len(data["conversations"]), "messages")
        res = await s.call_tool("search_tickets", {"query": "tag:'hinglish'"})
        print("hinglish tickets:", json.loads(res.content[0].text)["total"])


asyncio.run(main())
