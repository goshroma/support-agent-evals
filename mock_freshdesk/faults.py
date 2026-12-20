import json
from fnmatch import fnmatchcase
from typing import Literal

from pydantic import BaseModel, Field

FaultKind = Literal["status", "delay", "malformed", "wrong_shape", "drop_fields", "empty"]
BODY_FAULTS = {"malformed", "wrong_shape", "drop_fields", "empty"}


class FaultRule(BaseModel):
    path: str
    method: str = "GET"
    kind: FaultKind
    status: int = 500
    retry_after: str | None = None
    delay_s: float = 0.0
    fields: list[str] = Field(default_factory=list)
    skip: int = 0
    times: int | None = None
    seen: int = 0
    fired: int = 0

    def matches(self, method: str, path: str) -> bool:
        return self.method.upper() == method.upper() and fnmatchcase(path, self.path)


class FaultController:
    def __init__(self):
        self.rules: list[FaultRule] = []
        self.log: list[dict] = []

    def add(self, rules: list[FaultRule]) -> None:
        self.rules.extend(rules)

    def reset(self) -> None:
        self.rules.clear()
        self.log.clear()

    def select(self, method: str, path: str, query: str) -> FaultRule | None:
        chosen = None
        for rule in self.rules:
            if not rule.matches(method, path):
                continue
            rule.seen += 1
            if chosen is not None or rule.seen <= rule.skip:
                continue
            if rule.times is not None and rule.fired >= rule.times:
                continue
            rule.fired += 1
            chosen = rule
        self.log.append({"method": method, "path": path, "query": query, "fault": chosen.kind if chosen else None})
        return chosen


def _empty(payload):
    if isinstance(payload, list):
        return []
    if isinstance(payload, dict) and "results" in payload:
        return {**payload, "results": [], "total": 0}
    return {}


def _drop(payload, fields: list[str]):
    if isinstance(payload, list):
        return [_drop(item, fields) for item in payload]
    if isinstance(payload, dict) and "results" in payload:
        return {**payload, "results": _drop(payload["results"], fields)}
    if isinstance(payload, dict):
        return {k: v for k, v in payload.items() if k not in fields}
    return payload


def mutate_body(rule: FaultRule, body: bytes) -> bytes:
    if rule.kind == "malformed":
        return body[: max(1, len(body) // 2)]
    payload = json.loads(body)
    if rule.kind == "wrong_shape":
        payload = {"data": payload, "meta": {"version": "unexpected"}}
    elif rule.kind == "drop_fields":
        payload = _drop(payload, rule.fields)
    elif rule.kind == "empty":
        payload = _empty(payload)
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")
