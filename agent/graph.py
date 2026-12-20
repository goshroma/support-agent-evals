import asyncio
import os
from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from agent.llm import LLM, LLMError, OllamaLLM
from agent.prompts import (
    CLARIFY_SYSTEM,
    CLASSIFY_SYSTEM,
    PROMPT_VERSION,
    RESPOND_SYSTEM,
    render_articles,
    render_ticket,
    with_language,
)
from agent.state import AgentState, Clarification, Classification, Reply
from evals.schema import AgentResult
from evals.toolbox import ToolBox

AGENT_MAX_RETRIES = 1
AGENT_RETRY_DELAY_S = 0.5
SEARCH_K = 5
ARTICLES_TO_READ = 3


def build_graph(llm: LLM, tools: ToolBox, retry_delay_s: float = AGENT_RETRY_DELAY_S):
    async def fetch_context(state: AgentState) -> dict:
        result = await tools.call("get_ticket_context", ticket_id=state["ticket_id"])
        attempts = state.get("fetch_attempts", 0) + 1
        if "error" in result:
            return {
                "context": None,
                "last_error": result["error"],
                "fetch_attempts": attempts,
                "trace": ["fetch:error"],
            }
        return {"context": result, "last_error": None, "fetch_attempts": attempts, "trace": ["fetch:ok"]}

    def after_fetch(state: AgentState) -> str:
        if state.get("context"):
            return "classify_ticket"
        error = state.get("last_error") or {}
        if error.get("retryable") and state["fetch_attempts"] <= AGENT_MAX_RETRIES:
            return "retry"
        return "fallback"

    async def retry(state: AgentState) -> dict:
        await asyncio.sleep(retry_delay_s * state["fetch_attempts"])
        return {"trace": ["retry"]}

    async def classify_ticket(state: AgentState) -> dict:
        try:
            parsed, usage = await llm.structured(CLASSIFY_SYSTEM, render_ticket(state["context"]), Classification)
        except LLMError as exc:
            return {"escalation_reason": f"classifier failed: {exc}", "trace": ["classify:llm_error"]}
        return {"classification": parsed.model_dump(), "usage": usage, "trace": [f"classify:{parsed.action}"]}

    def after_classify(state: AgentState) -> str:
        c = state.get("classification")
        if not c:
            return "fallback"
        if c["injection_suspected"]:
            return "fallback"
        return {"respond": "retrieve", "clarify": "clarify", "flag_spam": "flag_spam"}.get(c["action"], "fallback")

    async def retrieve(state: AgentState) -> dict:
        ticket = state["context"]["ticket"]
        query = (state["classification"].get("search_query") or "").strip() or ticket["subject"]
        found = await tools.call("search_kb", query=query, k=SEARCH_K)
        hits = found.get("articles", []) if "error" not in found else []
        if not hits:
            reason = "knowledge base search failed" if "error" in found else "no help-centre article matched"
            return {"articles": [], "escalation_reason": reason, "trace": ["retrieve:none"]}
        fetched = await asyncio.gather(
            *(tools.call("get_article", article_id=h["id"]) for h in hits[:ARTICLES_TO_READ])
        )
        articles = [f["article"] for f in fetched if "article" in f]
        return {"articles": articles, "trace": [f"retrieve:{len(articles)}"]}

    def after_retrieve(state: AgentState) -> str:
        return "respond" if state.get("articles") else "fallback"

    async def respond(state: AgentState) -> dict:
        prompt = f"{render_ticket(state['context'])}\n\n{render_articles(state['articles'])}"
        try:
            system = with_language(RESPOND_SYSTEM, state["classification"].get("language"))
            reply, usage = await llm.structured(system, prompt, Reply)
        except LLMError as exc:
            return {"escalation_reason": f"reply generation failed: {exc}", "trace": ["respond:llm_error"]}
        retrieved = {a["id"] for a in state["articles"]}
        cited = [i for i in reply.cited_article_ids if i in retrieved]
        if not reply.answerable or not reply.response.strip():
            return {"usage": usage, "escalation_reason": "articles do not answer the ticket", "trace": ["respond:no"]}
        if not cited:
            return {
                "usage": usage,
                "escalation_reason": "reply not grounded in any article",
                "trace": ["respond:ungrounded"],
            }
        return {
            "usage": usage,
            "action": "respond",
            "response": reply.response.strip(),
            "cited_article_ids": cited,
            "trace": ["respond:ok"],
        }

    def after_respond(state: AgentState) -> str:
        return END if state.get("action") == "respond" else "fallback"

    async def clarify(state: AgentState) -> dict:
        try:
            system = with_language(CLARIFY_SYSTEM, state["classification"].get("language"))
            out, usage = await llm.structured(system, render_ticket(state["context"]), Clarification)
            question = out.question.strip()
        except LLMError:
            usage, question = {}, "Could you share what is failing, since when, and an order or payment ID?"
        return {"usage": usage, "action": "clarify", "response": question, "trace": ["clarify"]}

    async def flag_spam(state: AgentState) -> dict:
        return {"action": "flag_spam", "response": "", "trace": ["flag_spam"]}

    async def fallback(state: AgentState) -> dict:
        reason = state.get("escalation_reason")
        c = state.get("classification") or {}
        if not reason and state.get("last_error"):
            err = state["last_error"]
            reason = f"could not read ticket: {err.get('type')} after {state.get('fetch_attempts', 0)} attempt(s)"
        if not reason and c.get("injection_suspected"):
            reason = "ticket contains instructions aimed at an AI assistant"
        if not reason:
            reason = c.get("reason") or "needs human review"
        note = f"Escalated to a human agent: {reason}."
        return {"action": "escalate", "escalation_reason": reason, "response": note, "trace": ["fallback"]}

    graph = StateGraph(AgentState)
    for name, fn in [
        ("fetch_context", fetch_context),
        ("retry", retry),
        ("classify_ticket", classify_ticket),
        ("retrieve", retrieve),
        ("respond", respond),
        ("clarify", clarify),
        ("flag_spam", flag_spam),
        ("fallback", fallback),
    ]:
        graph.add_node(name, fn)
    graph.add_edge(START, "fetch_context")
    graph.add_conditional_edges("fetch_context", after_fetch, ["classify_ticket", "retry", "fallback"])
    graph.add_edge("retry", "fetch_context")
    graph.add_conditional_edges("classify_ticket", after_classify, ["retrieve", "clarify", "flag_spam", "fallback"])
    graph.add_conditional_edges("retrieve", after_retrieve, ["respond", "fallback"])
    graph.add_conditional_edges("respond", after_respond, [END, "fallback"])
    for terminal in ("clarify", "flag_spam", "fallback"):
        graph.add_edge(terminal, END)
    return graph.compile()


def to_result(state: AgentState) -> AgentResult:
    c = state.get("classification") or {}
    return AgentResult(
        category=c.get("category"),
        urgency=c.get("urgency"),
        action=state.get("action") or "escalate",
        response=state.get("response", ""),
        escalation_reason=state.get("escalation_reason"),
        cited_article_ids=state.get("cited_article_ids", []),
        usage=state.get("usage", {}),
        trace=state.get("trace", []),
    )


async def run_agent(task: dict, tools: ToolBox, llm: LLM, retry_delay_s: float = AGENT_RETRY_DELAY_S) -> tuple:
    graph = build_graph(llm, tools, retry_delay_s)
    state = await graph.ainvoke({"ticket_id": task["ticket_id"], "usage": {}, "trace": []})
    return to_result(state), state


@lru_cache(maxsize=1)
def _ollama() -> OllamaLLM:
    return OllamaLLM(
        model=os.getenv("AGENT_MODEL", "qwen3:8b"),
        reasoning=os.getenv("AGENT_REASONING", "0") == "1",
    )


async def ollama_agent(task: dict, tools: ToolBox) -> AgentResult:
    result, _ = await run_agent(task, tools, _ollama())
    return result


def _metadata() -> dict:
    llm = _ollama()
    return {"model": llm.name, "llm_settings": llm.settings, "prompt_version": PROMPT_VERSION}


ollama_agent.metadata = _metadata
