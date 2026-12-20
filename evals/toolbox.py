import time
from collections.abc import Awaitable, Callable

from evals.schema import ToolCall
from src.tools import knowledge, tickets

ToolFn = Callable[..., Awaitable[dict]]

DEFAULT_TOOLS: dict[str, ToolFn] = {
    "list_tickets": tickets.list_tickets,
    "get_ticket": tickets.get_ticket,
    "get_ticket_context": tickets.get_ticket_context,
    "search_tickets": tickets.search_tickets,
    "list_conversations": tickets.list_conversations,
    "get_contact": tickets.get_contact,
    "get_article": tickets.get_article,
    "search_kb": knowledge.search_kb,
}


class UnknownToolError(Exception):
    pass


class ToolBox:
    def __init__(self, tools: dict[str, ToolFn] | None = None):
        self.tools = dict(tools or DEFAULT_TOOLS)
        self.calls: list[ToolCall] = []

    @property
    def names(self) -> list[str]:
        return sorted(self.tools)

    async def call(self, name: str, **args) -> dict:
        if name not in self.tools:
            raise UnknownToolError(name)
        started = time.perf_counter()
        result = await self.tools[name](**args)
        error = result.get("error") if isinstance(result, dict) else None
        found = result.get("articles", []) if name == "search_kb" and not error else []
        self.calls.append(
            ToolCall(
                name=name,
                args=args,
                ok=error is None,
                error_type=error.get("type") if error else None,
                retryable=error.get("retryable") if error else None,
                latency_ms=(time.perf_counter() - started) * 1000,
                result_ids=[a["id"] for a in found],
            )
        )
        return result
