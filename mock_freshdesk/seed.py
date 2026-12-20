import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
BASE_TIME = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
AGENT_IDS = (9001, 9002)


class _TextExtractor(HTMLParser):
    BLOCK_TAGS = {"p", "div", "br", "tr", "li", "table", "h1", "h2", "h3"}
    SKIP_TAGS = {"script", "style"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        elif tag in self.BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
        elif tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)


def html_to_text(html: str | None) -> str | None:
    if html is None:
        return None
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_timestamp(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _load(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _build_contact(row: dict) -> dict:
    created = BASE_TIME - timedelta(hours=row["h"])
    return {
        "id": row["id"],
        "name": row["name"],
        "email": row["email"],
        "phone": row["phone"],
        "mobile": None,
        "job_title": row["job_title"],
        "language": row["language"],
        "time_zone": "Chennai",
        "active": row.get("active", True),
        "company_id": None,
        "tags": [],
        "custom_fields": {},
        "created_at": iso(created),
        "updated_at": iso(created),
    }


def _build_ticket(row: dict) -> tuple[dict, datetime]:
    html = row["html"]
    if row.get("repeat"):
        lines = "".join(row["repeat_html"].format(n=n) for n in range(1, row["repeat"] + 1))
        html = html + lines
    created = BASE_TIME - timedelta(hours=row["h"])
    created_at = row.get("created_at_raw") or iso(created)
    if row.get("created_at_raw"):
        created = parse_timestamp(row["created_at_raw"])
    updated = min(created + timedelta(hours=row["h"] / 2), BASE_TIME)
    status = row["status"]
    ticket = {
        "id": row["id"],
        "subject": row["subject"],
        "description": html,
        "description_text": html_to_text(html),
        "status": status,
        "priority": row["priority"],
        "source": row["source"],
        "type": row["type"],
        "tags": row["tags"],
        "requester_id": row["requester_id"],
        "responder_id": AGENT_IDS[row["id"] % 2] if status != 2 else None,
        "group_id": None,
        "company_id": None,
        "product_id": None,
        "email_config_id": None,
        "spam": row.get("spam", False),
        "is_escalated": row["priority"] == 4,
        "fr_escalated": False,
        "cc_emails": [],
        "fwd_emails": [],
        "reply_cc_emails": [],
        "to_emails": None,
        "attachments": [],
        "custom_fields": row.get("custom_fields"),
        "due_by": iso(created + timedelta(hours=48)),
        "fr_due_by": iso(created + timedelta(hours=4)),
        "created_at": created_at,
        "updated_at": iso(updated),
    }
    for key in row.get("omit", []):
        ticket.pop(key, None)
    return ticket, created


def _build_conversation(ticket: dict, created: datetime, index: int, row: dict) -> dict:
    stamp = iso(created + timedelta(hours=row["h_after"]))
    return {
        "id": ticket["id"] * 100 + index,
        "ticket_id": ticket["id"],
        "body": row["html"],
        "body_text": html_to_text(row["html"]),
        "incoming": row["incoming"],
        "private": row["private"],
        "user_id": row["user_id"],
        "source": 0 if row["incoming"] else 2,
        "support_email": None,
        "to_emails": [],
        "from_email": None,
        "attachments": [],
        "created_at": stamp,
        "updated_at": stamp,
    }


def _build_article(row: dict, folder: dict, index: int) -> dict:
    stamp = iso(BASE_TIME - timedelta(days=60 - index))
    return {
        "id": row["id"],
        "type": 1,
        "category_id": folder["category_id"],
        "folder_id": row["folder_id"],
        "title": row["title"],
        "description": row["html"],
        "description_text": html_to_text(row["html"]),
        "status": 2,
        "agent_id": AGENT_IDS[index % 2],
        "tags": row["tags"],
        "hits": 40 + index * 7,
        "thumbs_up": index % 5,
        "thumbs_down": index % 3,
        "seo_data": {},
        "created_at": stamp,
        "updated_at": stamp,
    }


@dataclass
class Store:
    tickets: dict[int, dict] = field(default_factory=dict)
    ticket_created: dict[int, datetime] = field(default_factory=dict)
    contacts: dict[int, dict] = field(default_factory=dict)
    conversations: dict[int, list[dict]] = field(default_factory=dict)
    categories: dict[int, dict] = field(default_factory=dict)
    folders: dict[int, dict] = field(default_factory=dict)
    articles: dict[int, dict] = field(default_factory=dict)

    def tickets_newest_first(self) -> list[dict]:
        ids = sorted(self.tickets, key=lambda i: (self.ticket_created[i], i), reverse=True)
        return [self.tickets[i] for i in ids]


def load_store() -> Store:
    store = Store()
    for row in _load("contacts.json"):
        store.contacts[row["id"]] = _build_contact(row)
    for row in _load("tickets.json"):
        ticket, created = _build_ticket(row)
        store.tickets[ticket["id"]] = ticket
        store.ticket_created[ticket["id"]] = created
    for ticket_id, rows in _load("conversations.json").items():
        tid = int(ticket_id)
        store.conversations[tid] = [
            _build_conversation(store.tickets[tid], store.ticket_created[tid], i, row)
            for i, row in enumerate(rows, start=1)
        ]
    solutions = _load("solutions.json")
    for row in solutions["categories"]:
        store.categories[row["id"]] = {**row, "visible_in_portals": [1]}
    for row in solutions["folders"]:
        store.folders[row["id"]] = {**row, "visibility": 1}
    for index, row in enumerate(solutions["articles"]):
        folder = store.folders[row["folder_id"]]
        store.articles[row["id"]] = _build_article(row, folder, index)
    return store
