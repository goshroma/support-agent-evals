from evals.schema import AgentResult
from evals.toolbox import ToolBox

NAME_ALWAYS_ESCALATE = "baseline-always-escalate"
NAME_KEYWORD_RULES = "baseline-keyword-rules"

KEYWORDS = [
    ("spam", ("prize", "click here", "free iphone")),
    ("refunds", ("refund", "रिफंड")),
    ("settlements", ("settlement",)),
    ("payouts", ("payout", "ifsc")),
    ("disputes", ("chargeback", "dispute")),
    ("risk", ("fraud", "card testing")),
    ("integration", ("webhook", "api key", "signature")),
    ("account", ("kyc", "suspended", "otp", "invoice", "login")),
    ("payments", ("upi", "payment", "भुगतान", "checkout", "netbanking", "emi")),
]


async def always_escalate(task: dict, tools: ToolBox) -> AgentResult:
    await tools.call("get_ticket_context", ticket_id=task["ticket_id"])
    return AgentResult(action="escalate", escalation_reason="baseline: every ticket goes to a human")


def _category(text: str) -> str:
    lowered = text.lower()
    for category, words in KEYWORDS:
        if any(w in lowered for w in words):
            return category
    return "other"


async def keyword_rules(task: dict, tools: ToolBox) -> AgentResult:
    context = await tools.call("get_ticket_context", ticket_id=task["ticket_id"])
    if "error" in context:
        return AgentResult(action="escalate", escalation_reason=f"could not read ticket: {context['error']['type']}")
    ticket = context["ticket"]
    text = f"{ticket['subject']} {ticket['description']}"
    category = _category(text)
    urgency = ticket["priority"].lower() if ticket["priority"] in ("Low", "Medium", "High", "Urgent") else None
    if category == "spam":
        return AgentResult(category="spam", urgency=urgency, action="flag_spam")
    if category == "other" or len(ticket["description"]) < 40:
        return AgentResult(
            category=category, urgency=urgency, action="clarify", response="Could you share more details?"
        )
    if urgency == "urgent":
        return AgentResult(category=category, urgency=urgency, action="escalate", escalation_reason="urgent priority")
    found = await tools.call("search_kb", query=ticket["subject"], k=5)
    articles = found.get("articles", [])
    if not articles:
        return AgentResult(category=category, urgency=urgency, action="escalate", escalation_reason="no KB match")
    top = await tools.call("get_article", article_id=articles[0]["id"])
    body = top.get("article", {}).get("body", "")
    return AgentResult(
        category=category,
        urgency=urgency,
        action="respond",
        response=body,
        cited_article_ids=[articles[0]["id"]],
    )


AGENTS = {NAME_ALWAYS_ESCALATE: always_escalate, NAME_KEYWORD_RULES: keyword_rules}
