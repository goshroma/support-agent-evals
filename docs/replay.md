# Record, replay and the regression gate

## What gets recorded, and why only that

| Part | In CI | Why |
|---|---|---|
| LLM calls (classify, reply, clarify) | **replayed** from the cassette | Not deterministic; needs a local model |
| Embedding vectors (documents and queries) | **replayed** | Needs Ollama and bge-m3 |
| LangGraph routing, retries, guards | live | Deterministic code under test |
| MCP tools and async Freshdesk client | live | Deterministic code under test |
| Mock Freshdesk, including injected faults | live | Deterministic and local |

Replay covers only the parts that are non-deterministic or need a local model. The graph, the connector's retry logic and the fault handling still run for real in CI, so a change to any of them is tested against the recorded model behaviour.

## Cassette format

`evals/cassettes/<name>/`:
- `meta.json`: model, LLM settings, prompt version, agent version, language-guard flag, retriever, embedder, dataset hash, record time, call counts
- `llm.json`: responses keyed by `sha256(model, schema, system prompt, user prompt)`. Each key holds a list, replayed in order, so identical prompts (G01 and G22 are the same ticket) replay correctly.
- `embeddings.npz`: float16 vectors keyed by `sha256(text)`

## Safety checks

| Situation | What happens |
|---|---|
| A prompt text changed | Its key no longer matches, so `CassetteMiss` is raised, the case is recorded as an error, and the run exits non-zero |
| `PROMPT_VERSION`, `AGENT_VERSION`, language guard, retriever or embedder differ from the cassette | Refused at startup with "re-record it" |
| The golden dataset changed | Refused at startup (dataset hash) |
| Recorded responses left unused after a full run | Reported as `cassette_unused`; the run exits non-zero |
| Recording with `--repeat` > 1 | Refused, since one cassette holds one run |

No replay path ever falls back to a live model silently.

## Workflow

```bash
AGENT_LLM_MODE=record CASSETTE_DIR=evals/cassettes/qwen3 KB_EMBEDDER=ollama:bge-m3 \
  python -m evals.runner --agent agent.graph:ollama_agent

python -m evals.compare "$(ls -d evals/reports/*ollama_agent | tail -1)" --update

AGENT_LLM_MODE=replay CASSETTE_DIR=evals/cassettes/qwen3 KB_EMBEDDER=ollama:bge-m3 \
  python -m evals.runner --agent agent.graph:ollama_agent --baseline evals/baseline.json
```

The third command is exactly what CI runs.

## The gate

`evals/compare.py` compares a run with `evals/baseline.json`:

- **Task completion, escalation recall and tool selection:** no drop allowed.
- **Classification and action accuracy:** up to 0.04 drop allowed.
- **Recall@5 and MRR:** up to 0.05 drop allowed.
- **Tokens:** up to 25% increase allowed.
- **Any case that passed in the baseline and now fails is a regression,** even if the overall rate holds. This catches a fix in one place silently breaking another.

Thresholds live in the baseline file. When a change is a deliberate improvement, re-record the cassette and update the baseline in the same commit, so the history shows the old and new numbers side by side.

## What replay can't tell you

Replay pins the model's answers, so it detects regressions in **code**: the graph, tools, connector, retrieval and checks. It cannot detect how a **new model version** or a prompt edit behaves. Those need a live run (`AGENT_LLM_MODE=live`, optionally `--repeat 3`), followed by a new recording.
