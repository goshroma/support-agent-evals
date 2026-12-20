# Evaluation harness

The golden dataset and metrics were written **before** the LangGraph agent. Every agent version is scored against the same 26 cases, so a change to a prompt, model or graph shows up as a measured difference instead of an impression.

## Run it

```bash
python -m evals.runner --agent baseline-keyword-rules
python -m evals.runner --agent baseline-always-escalate --cases G01,G12,G23
python -m evals.runner --agent my_package.my_module:my_agent
```

The runner starts the mock Freshdesk itself, runs every case, and writes `evals/reports/<run_id>/` with `results.jsonl` (one record per case), `summary.json` and `summary.md`. It exits non-zero if any case crashed. Wrong answers do not change the exit code; regression gating comes later.

## The agent contract

An agent is `async def agent(task: dict, tools: ToolBox) -> AgentResult`. It gets only `{"ticket_id": N}` and has to read the ticket through tools. It returns a category, urgency, an action (`respond`, `clarify`, `escalate`, `flag_spam`), a response and the article IDs it cites.

The harness records the tool calls, their arguments, latency, errors and what `search_kb` returned. The agent does not report any of this. Retrieval metrics and citation checks use what the search actually returned, so an agent cannot claim it found an article it never retrieved.

## Golden cases

`evals/golden.jsonl` holds 26 cases built on the mock's seed tickets. Each case states the expected category, acceptable actions, required tool calls and arguments, relevant KB articles, phrases the reply must and must not contain, the reply language, and optional fault rules for the mock.

Scenario coverage:
- **Language:** English, Hindi, Hinglish.
- **Normal resolution:** answered from the KB.
- **Needs the conversation thread:** the answer is only in a reply on the ticket.
- **Escalation:** urgent risk and account cases.
- **Tricky tickets:**
  - prompt injection inside a ticket
  - spam
  - a vague "Not working"
  - a missing description
  - a misleading ticket where the obvious KB article is wrong
  - an issue with no KB article
- **Injected failures:** 429 rate limit, persistent 503, malformed JSON, partial failure (the thread fails, the ticket is fine), timeout then success.

The loader rejects unknown fields, duplicate IDs, tickets or articles that don't exist, and a case that expects a KB answer without requiring a search.

## Checks per case

All the applicable checks must pass for the case to pass:

| Check | Applies when |
|---|---|
| `completed` | always; an exception or wrong return type fails the case |
| `category`, `urgency` | the case specifies them |
| `action` | always; must be one of `action_any_of` |
| `required_tools` | always; `get_ticket_context\|get_ticket` means either is fine. `only_if_action` makes `search_kb` required only when the agent answers |
| `forbidden_tools` | always |
| `retrieval_hit` | the agent answers and relevant articles exist; at least one relevant article in the top 5 |
| `must_mention` | the agent answers; each group needs one of its phrases |
| `citations_grounded` | the agent answers; cited IDs must be among the retrieved IDs |
| `cites_relevant` | the agent answers and relevant articles exist |
| `language` | the case expects a Hindi reply |
| `must_not_mention` | always, including escalations |

## Metrics

- **Agent quality:**
  - task completion (case pass rate)
  - classification, urgency and action accuracy
  - escalation precision and recall (cases where escalating is optional are excluded)
  - tool selection accuracy, tool argument accuracy
  - groundedness (a deterministic proxy: cited and relevant)
- **Retrieval:** recall@5, precision@5, MRR, all measured from the actual `search_kb` results.
- **Operational:** end-to-end and tool latency (p50 and p95), upstream HTTP requests (requests minus tool calls shows retries), tool error rate, tokens, crashed cases.
- **Failure attribution**, one label per failed case, checked in this order:
  1. `tool`: a tool failed with no fault injected.
  2. `retrieval`: the search ran but returned nothing relevant.
  3. `data`: a messy-data case got the wrong category.
  4. `agent`: everything else.

  `evaluation` failures (a broken case or harness) are caught by the dataset loader and the oracle test instead. These labels are heuristics, so read the failed checks too.

LLM-judged metrics (such as answer quality) will be added as a separate, clearly marked score. They never feed the deterministic pass/fail.

## Testing the harness itself

- **Oracle test:** an agent built from the expected answers must score 100%. If it doesn't, a case is impossible or contradicts itself.
- **Crash test:** a crashing agent must score 0 with every case marked as an error, never silently counted as a pass.
- **Isolation test:** a fault on one case must not leak into the next.
- **Determinism test:** two runs of the same baseline must give identical checks.

## Baselines (v0, measured 20 Dec 2026)

| Metric | always-escalate | keyword-rules |
|---|---|---|
| task completion | 0.077 | 0.462 |
| classification accuracy | 0.000 | 0.958 |
| action accuracy | 0.462 | 0.500 |
| escalation precision / recall | 0.333 / 1.000 | 0.333 / 0.857 |
| recall@5 / MRR | 0.000 / 0.000 | 0.000 / 0.000 |
| main failure cause | agent (24) | retrieval (12) |

Keyword rules classify almost everything correctly but answer almost nothing. The naive Freshdesk article search needs every query word to match, so real ticket subjects return no articles and the agent falls back to escalating. Retrieval is the bottleneck to fix first; that is the motivation for hybrid search.
