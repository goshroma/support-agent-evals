import logging
from contextlib import asynccontextmanager

from mcp.server.fastmcp import FastMCP

from src.tools import knowledge, tickets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(server):
    try:
        yield
    finally:
        await tickets.close_client()


mcp = FastMCP("freshdesk-readonly", lifespan=lifespan)

for tool in (
    tickets.list_tickets,
    tickets.get_ticket,
    tickets.get_ticket_context,
    tickets.search_tickets,
    tickets.list_conversations,
    tickets.get_contact,
    tickets.get_article,
    knowledge.search_kb,
):
    mcp.tool()(tool)

if __name__ == "__main__":
    mcp.run()
