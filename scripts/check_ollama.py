import asyncio
import os
import sys
import time

import httpx

from agent.llm import LLMError, OllamaLLM
from agent.state import Classification

HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL = os.getenv("AGENT_MODEL", "qwen3:8b")
TICKET = (
    "<ticket>\nSubject: refund kab milega??\nPriority: Medium\nDescription:\n3 din ho gaye, paisa nahi aaya.\n</ticket>"
)


async def main() -> int:
    try:
        async with httpx.AsyncClient(timeout=5) as http:
            tags = (await http.get(f"{HOST}/api/tags")).json()
    except httpx.HTTPError as exc:
        print(f"Ollama not reachable at {HOST}: {exc}. Is the Ollama app running?")
        return 1
    names = [m["name"] for m in tags.get("models", [])]
    if MODEL not in names:
        print(f"{MODEL} not pulled. Available: {names}. Run: ollama pull {MODEL}")
        return 1
    llm = OllamaLLM(model=MODEL)
    started = time.perf_counter()
    try:
        parsed, usage = await llm.structured("Classify this support ticket.", TICKET, Classification)
    except LLMError as exc:
        print(f"Structured call failed: {exc}")
        return 1
    print(f"OK {MODEL} in {time.perf_counter() - started:.1f}s, tokens {usage}")
    print(parsed.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
