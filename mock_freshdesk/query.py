import re
from collections.abc import Callable
from datetime import UTC, datetime

from mock_freshdesk.seed import parse_timestamp

Predicate = Callable[[dict], bool]

TOKEN = re.compile(
    r"\s*(?:(?P<lpar>\()|(?P<rpar>\))|(?P<op>AND|OR)\b|"
    r"(?P<field>[a-z_]+):(?P<cmp>[<>])?(?P<value>'(?:[^'\\]|\\.)*'|-?\d+|null))"
)
INT_FIELDS = {"status", "priority", "requester_id", "responder_id", "group_id"}
STRING_FIELDS = {"type", "tag"}
DATE_FIELDS = {"created_at", "updated_at", "due_by"}


class QueryError(ValueError):
    pass


def _tokenize(query: str) -> list[tuple[str, tuple]]:
    tokens, pos = [], 0
    while pos < len(query):
        if query[pos:].strip() == "":
            break
        match = TOKEN.match(query, pos)
        if not match:
            raise QueryError(f"Unexpected input at position {pos}")
        if match["lpar"]:
            tokens.append(("(", ()))
        elif match["rpar"]:
            tokens.append((")", ()))
        elif match["op"]:
            tokens.append((match["op"], ()))
        else:
            tokens.append(("COND", (match["field"], match["cmp"], match["value"])))
        pos = match.end()
    return tokens


def _value(raw: str):
    if raw == "null":
        return None
    if raw.startswith("'"):
        return raw[1:-1].replace("\\'", "'")
    return int(raw)


def _date(raw) -> datetime:
    try:
        return datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=UTC)
    except (TypeError, ValueError):
        raise QueryError(f"Invalid date {raw!r}, expected 'YYYY-MM-DD'") from None


def _condition(field: str, cmp: str | None, raw: str) -> Predicate:
    value = _value(raw)
    if field in DATE_FIELDS:
        if cmp is None:
            raise QueryError(f"{field} needs :> or :< comparison")
        bound = _date(value)

        def compare(ticket):
            stamp = ticket.get(field)
            if not stamp:
                return False
            actual = parse_timestamp(stamp)
            return actual >= bound if cmp == ">" else actual <= bound

        return compare
    if cmp is not None:
        raise QueryError(f"{field} does not support comparisons")
    if field in INT_FIELDS:
        if value is not None and not isinstance(value, int):
            raise QueryError(f"{field} expects an integer")
        return lambda ticket: ticket.get(field) == value
    if field == "tag":
        if not isinstance(value, str):
            raise QueryError("tag expects a quoted string")
        return lambda ticket: value in (ticket.get("tags") or [])
    if field == "type":
        if value is not None and not isinstance(value, str):
            raise QueryError("type expects a quoted string")
        return lambda ticket: ticket.get("type") == value
    if field.startswith("cf_"):
        return lambda ticket: (ticket.get("custom_fields") or {}).get(field) == value
    raise QueryError(f"Unsupported field {field!r}")


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos][0] if self.pos < len(self.tokens) else None

    def take(self):
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def parse(self) -> Predicate:
        if not self.tokens:
            raise QueryError("Query is empty")
        predicate = self.or_expr()
        if self.pos != len(self.tokens):
            raise QueryError(f"Unexpected {self.peek()!r}")
        return predicate

    def or_expr(self) -> Predicate:
        parts = [self.and_expr()]
        while self.peek() == "OR":
            self.take()
            parts.append(self.and_expr())
        return parts[0] if len(parts) == 1 else lambda t: any(p(t) for p in parts)

    def and_expr(self) -> Predicate:
        parts = [self.atom()]
        while self.peek() == "AND":
            self.take()
            parts.append(self.atom())
        return parts[0] if len(parts) == 1 else lambda t: all(p(t) for p in parts)

    def atom(self) -> Predicate:
        kind = self.peek()
        if kind == "(":
            self.take()
            inner = self.or_expr()
            if self.peek() != ")":
                raise QueryError("Missing closing parenthesis")
            self.take()
            return inner
        if kind == "COND":
            return _condition(*self.take()[1])
        raise QueryError(f"Expected a condition, got {kind!r}")


def compile_query(query: str) -> Predicate:
    return _Parser(_tokenize(query)).parse()
