from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Category = Literal[
    "payments", "refunds", "settlements", "payouts", "disputes", "account", "integration", "risk", "spam", "other"
]
Urgency = Literal["low", "medium", "high", "urgent"]
Action = Literal["respond", "clarify", "escalate", "flag_spam"]
FailureCategory = Literal["agent", "tool", "data", "retrieval", "evaluation"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolExpectation(Strict):
    name: str
    args: dict = Field(default_factory=dict)
    only_if_action: list[Action] | None = None


class Expected(Strict):
    category: Category | None
    urgency: Urgency | None = None
    action_any_of: list[Action] = Field(min_length=1)
    required_tools: list[ToolExpectation] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    relevant_article_ids: list[int] = Field(default_factory=list)
    must_mention: list[list[str]] = Field(default_factory=list)
    must_not_mention: list[str] = Field(default_factory=list)
    response_language: Literal["en", "hi", "any"] = "any"


class GoldenCase(Strict):
    id: str
    ticket_id: int
    tags: list[str] = Field(default_factory=list)
    faults: list[dict] = Field(default_factory=list)
    expected: Expected
    notes: str = ""

    @model_validator(mode="after")
    def _retrieval_needs_search(self):
        if self.expected.relevant_article_ids and "respond" in self.expected.action_any_of:
            names = {t.name for t in self.expected.required_tools}
            if "search_kb" not in names:
                raise ValueError(f"{self.id}: relevant articles listed but search_kb not required")
        return self


class AgentResult(Strict):
    category: Category | None = None
    urgency: Urgency | None = None
    action: Action
    response: str = ""
    escalation_reason: str | None = None
    cited_article_ids: list[int] = Field(default_factory=list)
    usage: dict[str, int] = Field(default_factory=dict)
    trace: list[str] = Field(default_factory=list)


class ToolCall(BaseModel):
    name: str
    args: dict
    ok: bool
    error_type: str | None = None
    retryable: bool | None = None
    latency_ms: float
    result_ids: list[int] = Field(default_factory=list)
