# Support agent (LangGraph)

A workflow graph, not a free-roaming ReAct loop. The LLM makes the judgement calls: classify the ticket, write the reply, ask a clarifying question. The graph decides which tools run, in what order, and what happens on failure. Every path is a named node and edge, so each one is testable on its own and explainable in an interview.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	fetch_context(fetch_context)
	retry(retry)
	classify_ticket(classify_ticket)
	retrieve(retrieve)
	respond(respond)
	clarify(clarify)
	flag_spam(flag_spam)
	fallback(fallback)
	__end__([<p>__end__</p>]):::last
	__start__ --> fetch_context;
	classify_ticket -.-> clarify;
	classify_ticket -.-> fallback;
	classify_ticket -.-> flag_spam;
	classify_ticket -.-> retrieve;
	fetch_context -.-> classify_ticket;
	fetch_context -.-> fallback;
	fetch_context -.-> retry;
	respond -.-> __end__;
	respond -.-> fallback;
	retrieve -.-> fallback;
	retrieve -.-> respond;
	retry --> fetch_context;
	clarify --> __end__;
	fallback --> __end__;
	flag_spam --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Solid arrows always run. Dotted arrows are conditional edges.

## Nodes

| Node | Does | LLM? |
|---|---|---|
| `fetch_context` | `get_ticket_context`: ticket, requester and thread, fetched in parallel | no |
| `retry` | waits, then loops back to `fetch_context` | no |
| `classify_ticket` | category, urgency, language, action, search query, injection flag | yes |
| `retrieve` | `search_kb`, then reads the top 3 articles in parallel | no |
| `respond` | writes a reply from the ticket and articles, with citations | yes |
| `clarify` | asks for the missing details | yes, with a fixed fallback question |
| `flag_spam` | marks spam, no reply | no |
| `fallback` | escalates to a human with a reason | no, on purpose |

## Conditional edges

| From | Condition | To |
|---|---|---|
| `fetch_context` | ticket loaded | `classify_ticket` |
| | error is `retryable` and the agent retry budget (1) is not used up | `retry` |
| | non-retryable error, or the budget is used up | `fallback` |
| `classify_ticket` | action `respond` | `retrieve` |
| | action `clarify` / `flag_spam` | `clarify` / `flag_spam` |
| | action `escalate`, injection suspected, or LLM error | `fallback` |
| `retrieve` | at least one article read | `respond` |
| | no match or search failed | `fallback` |
| `respond` | answerable and cites at least one retrieved article | end |
| | not answerable, no valid citation, or LLM error | `fallback` |

## Design decisions

- **Two retry layers with separate budgets.** The connector retries the HTTP call (2 retries, backoff and jitter, honouring `Retry-After`). The agent's `retry` node retries the whole step once, only when the connector reports the error as `retryable`. In the worst case that's 2 × 3 = 6 attempts per endpoint. The connector's 20 s deadline only stops new retry waits, so with a 10 s request timeout a single connector call can take about 30 s, and the worst case before escalating is about 60 s. If both layers retried freely, one tool call could multiply into a flood of requests during an outage.
- **Fallback text is deterministic.** The escalation note is built from the error or the classifier's reason, never generated from ticket text. That means a prompt-injection ticket cannot steer what gets written.
- **Grounding is enforced in code, not only in the prompt.** The reply must cite IDs that were actually retrieved. Invented IDs are dropped, and a reply with no valid citation is escalated, not sent.
- **Ticket text is wrapped in `<ticket>` tags and declared untrusted** in every system prompt. The tools are read-only, so even a successful injection could not change data.
- **Structured output** through Ollama's JSON-schema mode, validated by Pydantic. If the output can't be parsed, that's an `LLMError`, which routes to `fallback` instead of crashing.
- **Temperature 0 with a fixed seed** for repeatable evals. Thinking mode is off by default for speed; `AGENT_REASONING=1` turns it on, which gives a natural ablation.

## State

`ticket_id`, `context`, `fetch_attempts`, `last_error`, `classification`, `articles`, `action`, `response`, `cited_article_ids`, `escalation_reason`, `usage` (summed across LLM calls by a reducer), and `trace` (the list of nodes visited, also built by a reducer). For example: `["fetch:error", "retry", "fetch:ok", "classify:respond", "retrieve:1", "respond:ok"]`.

## Run it

```bash
python -m scripts.check_ollama
python -m evals.runner --agent agent.graph:ollama_agent
AGENT_MODEL=gpt-oss:20b python -m evals.runner --agent agent.graph:ollama_agent
```
