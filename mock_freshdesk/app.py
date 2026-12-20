import asyncio
import base64
import binascii
import json
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from mock_freshdesk.faults import BODY_FAULTS, FaultController, FaultRule, mutate_body
from mock_freshdesk.query import QueryError, compile_query
from mock_freshdesk.seed import Store, load_store

DEFAULT_API_KEY = "mock-api-key"
LIST_HIDDEN_FIELDS = ("description", "description_text")
SEARCH_PAGE_SIZE = 30
MAX_SEARCH_PAGE = 10
MAX_PER_PAGE = 100
DEFAULT_PER_PAGE = 30


class FaultBatch(BaseModel):
    rules: list[FaultRule]


def validation_error(field: str, message: str, code: str = "invalid_value") -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "description": "Validation failed",
            "errors": [{"field": field, "message": message, "code": code}],
        },
    )


def not_found() -> JSONResponse:
    return JSONResponse(status_code=404, content={"code": "not_found", "message": "Resource not found"})


def _summary(ticket: dict) -> dict:
    return {k: v for k, v in ticket.items() if k not in LIST_HIDDEN_FIELDS}


def _paginate(request: Request, items: list, page: int, per_page: int):
    if page < 1:
        return validation_error("page", "It should be a positive integer")
    if not 1 <= per_page <= MAX_PER_PAGE:
        return validation_error("per_page", f"It should be between 1 and {MAX_PER_PAGE}")
    start = (page - 1) * per_page
    chunk = items[start : start + per_page]
    headers = {}
    if start + per_page < len(items):
        next_url = request.url.include_query_params(page=page + 1, per_page=per_page)
        headers["Link"] = f'<{next_url}>; rel="next"'
    return JSONResponse(content=chunk, headers=headers)


def _authorized(request: Request, api_key: str) -> bool:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "basic" or not token:
        return False
    try:
        user = base64.b64decode(token).decode("utf-8").split(":", 1)[0]
    except (binascii.Error, UnicodeDecodeError):
        return False
    return user == api_key


def _load_fault_file(controller: FaultController) -> None:
    path = os.getenv("MOCK_FAULTS_FILE")
    if path:
        rules = json.loads(Path(path).read_text(encoding="utf-8"))["rules"]
        controller.add([FaultRule(**rule) for rule in rules])


def create_app(store: Store | None = None, api_key: str | None = None) -> FastAPI:
    store = store or load_store()
    api_key = api_key or os.getenv("MOCK_FRESHDESK_API_KEY", DEFAULT_API_KEY)
    faults = FaultController()
    _load_fault_file(faults)

    app = FastAPI(title="Mock Freshdesk API v2", version="0.1.0")
    app.state.store = store
    app.state.faults = faults

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        field = str(first["loc"][-1]) if first.get("loc") else "request"
        return validation_error(field, first.get("msg", "Invalid value"), "datatype_mismatch")

    @app.middleware("http")
    async def gateway(request: Request, call_next):
        path = request.url.path
        if not path.startswith("/api/"):
            return await call_next(request)
        rule = faults.select(request.method, path, request.url.query)
        if rule and rule.kind == "status":
            headers = {"Retry-After": rule.retry_after} if rule.retry_after else {}
            return JSONResponse(
                status_code=rule.status,
                content={"code": "injected_fault", "message": f"Injected HTTP {rule.status}"},
                headers=headers,
            )
        if rule and rule.kind == "delay":
            await asyncio.sleep(rule.delay_s)
        if request.method != "GET":
            return JSONResponse(status_code=405, content={"code": "method_not_allowed", "message": "Mock is read-only"})
        if not _authorized(request, api_key):
            return JSONResponse(
                status_code=401,
                content={"code": "invalid_credentials", "message": "You have to be logged in to perform this action."},
            )
        response = await call_next(request)
        if not rule or rule.kind not in BODY_FAULTS or response.status_code != 200:
            return response
        body = b"".join([chunk async for chunk in response.body_iterator])
        headers = {k: v for k, v in response.headers.items() if k.lower() != "content-length"}
        return Response(mutate_body(rule, body), status_code=200, headers=headers, media_type="application/json")

    @app.get("/api/v2/tickets")
    async def list_tickets(request: Request, page: int = 1, per_page: int = DEFAULT_PER_PAGE):
        items = [_summary(t) for t in store.tickets_newest_first()]
        return _paginate(request, items, page, per_page)

    @app.get("/api/v2/tickets/{ticket_id}")
    async def get_ticket(ticket_id: int, include: str | None = None):
        ticket = store.tickets.get(ticket_id)
        if ticket is None:
            return not_found()
        if include not in (None, "requester"):
            return validation_error("include", "It should be one of these values: 'requester'")
        payload = dict(ticket)
        if include == "requester":
            contact = store.contacts.get(ticket.get("requester_id"))
            payload["requester"] = (
                {k: contact[k] for k in ("id", "name", "email", "mobile", "phone")} if contact else None
            )
        return payload

    @app.get("/api/v2/tickets/{ticket_id}/conversations")
    async def list_conversations(request: Request, ticket_id: int, page: int = 1, per_page: int = DEFAULT_PER_PAGE):
        if ticket_id not in store.tickets:
            return not_found()
        return _paginate(request, store.conversations.get(ticket_id, []), page, per_page)

    @app.get("/api/v2/contacts/{contact_id}")
    async def get_contact(contact_id: int):
        contact = store.contacts.get(contact_id)
        return contact if contact else not_found()

    @app.get("/api/v2/search/tickets")
    async def search_tickets(query: str | None = None, page: int = 1):
        if not query:
            return validation_error("query", "It should not be blank", "missing_field")
        if len(query) < 2 or not (query.startswith('"') and query.endswith('"')):
            return validation_error("query", "Query must be enclosed in double quotes")
        if not 1 <= page <= MAX_SEARCH_PAGE:
            return validation_error("page", f"It should be between 1 and {MAX_SEARCH_PAGE}")
        try:
            predicate = compile_query(query[1:-1])
        except QueryError as exc:
            return validation_error("query", str(exc))
        matches = [_summary(t) for t in store.tickets_newest_first() if predicate(t)]
        start = (page - 1) * SEARCH_PAGE_SIZE
        return {"results": matches[start : start + SEARCH_PAGE_SIZE], "total": len(matches)}

    @app.get("/api/v2/solutions/categories")
    async def list_categories():
        return list(store.categories.values())

    @app.get("/api/v2/solutions/categories/{category_id}/folders")
    async def list_folders(category_id: int):
        if category_id not in store.categories:
            return not_found()
        return [f for f in store.folders.values() if f["category_id"] == category_id]

    @app.get("/api/v2/solutions/folders/{folder_id}/articles")
    async def list_articles(request: Request, folder_id: int, page: int = 1, per_page: int = DEFAULT_PER_PAGE):
        if folder_id not in store.folders:
            return not_found()
        items = [a for a in store.articles.values() if a["folder_id"] == folder_id]
        return _paginate(request, items, page, per_page)

    @app.get("/api/v2/solutions/articles/{article_id}")
    async def get_article(article_id: int):
        article = store.articles.get(article_id)
        return article if article else not_found()

    @app.get("/api/v2/search/solutions")
    async def search_solutions(term: str | None = None):
        if not term or not term.strip():
            return validation_error("term", "It should not be blank", "missing_field")
        words = term.lower().split()
        hits = [
            a
            for a in store.articles.values()
            if all(w in f"{a['title']} {a['description_text']}".lower() for w in words)
        ]
        return hits[:SEARCH_PAGE_SIZE]

    @app.post("/__mock/faults")
    async def add_faults(batch: FaultBatch):
        faults.add(batch.rules)
        return {"rules": [r.model_dump() for r in faults.rules]}

    @app.get("/__mock/faults")
    async def get_faults():
        return {"rules": [r.model_dump() for r in faults.rules]}

    @app.delete("/__mock/faults")
    async def reset_faults():
        faults.reset()
        return {"rules": []}

    @app.get("/__mock/requests")
    async def get_requests():
        return faults.log

    return app


app = create_app()
