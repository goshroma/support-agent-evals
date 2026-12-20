import os
from collections.abc import Callable
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    pass


class LLM(Protocol):
    name: str

    async def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, dict[str, int]]: ...


class OllamaLLM:
    def __init__(
        self,
        model: str = "qwen3:8b",
        reasoning: bool = False,
        temperature: float = 0.0,
        seed: int = 7,
        num_ctx: int = 8192,
        base_url: str | None = None,
    ):
        from langchain_ollama import ChatOllama

        self.name = f"ollama/{model}" + ("+think" if reasoning else "")
        self.settings = {"model": model, "reasoning": reasoning, "temperature": temperature, "seed": seed}
        self._chat = ChatOllama(
            model=model,
            reasoning=reasoning,
            temperature=temperature,
            seed=seed,
            num_ctx=num_ctx,
            base_url=base_url or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
        )

    async def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, dict[str, int]]:
        runnable = self._chat.with_structured_output(schema, method="json_schema", include_raw=True)
        try:
            out = await runnable.ainvoke([("system", system), ("human", user)])
        except Exception as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        if out.get("parsing_error") or out.get("parsed") is None:
            raise LLMError(f"unparseable {schema.__name__}: {out.get('parsing_error')}")
        meta = getattr(out["raw"], "usage_metadata", None) or {}
        usage = {"input_tokens": meta.get("input_tokens", 0), "output_tokens": meta.get("output_tokens", 0)}
        return out["parsed"], usage


class ScriptedLLM:
    def __init__(self, responses: dict[str, Callable[[str], BaseModel | Exception]], name: str = "scripted"):
        self.name = name
        self.responses = responses
        self.calls: list[tuple[str, str]] = []
        self.systems: list[str] = []

    async def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, dict[str, int]]:
        self.calls.append((schema.__name__, user))
        self.systems.append(system)
        produced = self.responses[schema.__name__](user)
        if isinstance(produced, Exception):
            raise produced
        return produced, {"input_tokens": len(user) // 4, "output_tokens": 20}
