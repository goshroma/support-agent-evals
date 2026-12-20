import re
from datetime import UTC, datetime
from html.parser import HTMLParser

STATUS_LABELS = {2: "Open", 3: "Pending", 4: "Resolved", 5: "Closed"}
PRIORITY_LABELS = {1: "Low", 2: "Medium", 3: "High", 4: "Urgent"}
MAX_TEXT_LENGTH = 2000


class _Stripper(HTMLParser):
    BLOCK = {"p", "div", "br", "tr", "li", "table"}
    SKIP = {"script", "style"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def strip_html(html: str | None) -> str:
    if not html:
        return ""
    stripper = _Stripper()
    stripper.feed(html)
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in "".join(stripper.parts).splitlines())
    return "\n".join(line for line in lines if line)


def _truncate(text: str | None) -> str:
    text = (text or "").strip()
    if len(text) <= MAX_TEXT_LENGTH:
        return text
    return text[:MAX_TEXT_LENGTH] + "... [truncated]"


def _text(raw: dict, text_key: str, html_key: str) -> str:
    text = raw.get(text_key)
    if isinstance(text, str) and text.strip():
        return _truncate(text)
    return _truncate(strip_html(raw.get(html_key)))


def normalize_timestamp(value) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _label(labels: dict, value) -> str:
    return labels.get(value, f"Other ({value})")


def _list(value) -> list:
    return value if isinstance(value, list) else []


def normalize_ticket(raw: dict, include_description: bool = True) -> dict:
    ticket = {
        "id": raw.get("id"),
        "subject": raw.get("subject") or "",
        "status": _label(STATUS_LABELS, raw.get("status")),
        "priority": _label(PRIORITY_LABELS, raw.get("priority")),
        "type": raw.get("type"),
        "tags": _list(raw.get("tags")),
        "requester_id": raw.get("requester_id"),
        "custom_fields": raw.get("custom_fields") if isinstance(raw.get("custom_fields"), dict) else {},
        "created_at": normalize_timestamp(raw.get("created_at")),
        "updated_at": normalize_timestamp(raw.get("updated_at")),
    }
    if include_description:
        ticket["description"] = _text(raw, "description_text", "description")
    return ticket


def normalize_conversation(raw: dict) -> dict:
    return {
        "id": raw.get("id"),
        "body": _text(raw, "body_text", "body"),
        "from_customer": raw.get("incoming"),
        "private_note": raw.get("private"),
        "user_id": raw.get("user_id"),
        "created_at": normalize_timestamp(raw.get("created_at")),
    }


def normalize_contact(raw: dict) -> dict:
    return {
        "id": raw.get("id"),
        "name": raw.get("name") or "",
        "email": raw.get("email"),
        "phone": raw.get("phone") or raw.get("mobile"),
        "language": raw.get("language"),
        "active": raw.get("active"),
    }


def normalize_article(raw: dict) -> dict:
    return {
        "id": raw.get("id"),
        "title": raw.get("title") or "",
        "body": _text(raw, "description_text", "description"),
        "category_id": raw.get("category_id"),
        "folder_id": raw.get("folder_id"),
        "tags": _list(raw.get("tags")),
        "updated_at": normalize_timestamp(raw.get("updated_at")),
    }
