import hashlib
import json
import os
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np
from pydantic import BaseModel

CASSETTE_FORMAT = 1
Mode = Literal["live", "record", "replay"]
T = TypeVar("T", bound=BaseModel)


class CassetteError(Exception):
    pass


class CassetteMiss(CassetteError):
    pass


def llm_key(model: str, schema: str, system: str, user: str) -> str:
    raw = json.dumps([model, schema, system, user], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


class Cassette:
    def __init__(self, directory: Path, meta: dict | None = None):
        self.directory = Path(directory)
        self.meta = meta or {}
        self.llm: dict[str, list[dict]] = {}
        self.vectors: dict[str, np.ndarray] = {}
        self._cursor: dict[str, int] = {}

    @classmethod
    def load(cls, directory: Path) -> "Cassette":
        directory = Path(directory)
        meta_path = directory / "meta.json"
        if not meta_path.exists():
            raise CassetteError(f"no cassette at {directory}; record one with AGENT_LLM_MODE=record")
        cassette = cls(directory, json.loads(meta_path.read_text(encoding="utf-8")))
        if cassette.meta.get("format") != CASSETTE_FORMAT:
            raise CassetteError(f"cassette format {cassette.meta.get('format')} != {CASSETTE_FORMAT}")
        cassette.llm = json.loads((directory / "llm.json").read_text(encoding="utf-8"))
        vectors_path = directory / "embeddings.npz"
        if vectors_path.exists():
            with np.load(vectors_path) as stored:
                cassette.vectors = {k: stored[k].astype(np.float32) for k in stored.files}
        return cassette

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        meta = {
            **self.meta,
            "format": CASSETTE_FORMAT,
            "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "llm_calls": sum(len(v) for v in self.llm.values()),
            "vectors": len(self.vectors),
        }
        (self.directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (self.directory / "llm.json").write_text(json.dumps(self.llm, ensure_ascii=False, indent=1), encoding="utf-8")
        if self.vectors:
            np.savez_compressed(
                self.directory / "embeddings.npz", **{k: v.astype(np.float16) for k, v in self.vectors.items()}
            )

    def record_llm(self, key: str, schema: str, payload: dict, usage: dict) -> None:
        self.llm.setdefault(key, []).append({"schema": schema, "response": payload, "usage": usage})

    def next_llm(self, key: str) -> dict:
        entries = self.llm.get(key)
        index = self._cursor.get(key, 0)
        if not entries or index >= len(entries):
            raise CassetteMiss(f"no recorded LLM response for key {key} (call #{index + 1})")
        self._cursor[key] = index + 1
        return entries[index]

    def unused_llm(self) -> int:
        return sum(len(v) - self._cursor.get(k, 0) for k, v in self.llm.items())

    def rewind(self) -> None:
        self._cursor.clear()

    def check_compatible(self, expected: dict) -> None:
        for field, value in expected.items():
            recorded = self.meta.get(field)
            if recorded is not None and value is not None and recorded != value:
                raise CassetteError(f"cassette recorded with {field}={recorded!r}, code has {value!r}: re-record it")


class RecordingLLM:
    def __init__(self, inner, cassette: Cassette):
        self.inner = inner
        self.cassette = cassette
        self.name = inner.name
        self.settings = getattr(inner, "settings", {})

    async def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, dict[str, int]]:
        parsed, usage = await self.inner.structured(system, user, schema)
        key = llm_key(self.name, schema.__name__, system, user)
        self.cassette.record_llm(key, schema.__name__, parsed.model_dump(), usage)
        return parsed, usage


class ReplayLLM:
    def __init__(self, cassette: Cassette):
        self.cassette = cassette
        self.name = cassette.meta.get("model", "replay")
        self.settings = {"replay": str(cassette.directory)}

    async def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, dict[str, int]]:
        entry = self.cassette.next_llm(llm_key(self.name, schema.__name__, system, user))
        if entry["schema"] != schema.__name__:
            raise CassetteMiss(f"recorded {entry['schema']}, requested {schema.__name__}")
        return schema.model_validate(entry["response"]), dict(entry["usage"])


class RecordingEmbedder:
    def __init__(self, inner, cassette: Cassette):
        self.inner = inner
        self.cassette = cassette
        self.name = inner.name

    async def embed(self, texts: list[str], cache: bool = True) -> np.ndarray:
        matrix = await self.inner.embed(texts, cache=cache)
        for text, row in zip(texts, matrix, strict=True):
            self.cassette.vectors[text_key(text)] = np.asarray(row, dtype=np.float32)
        return matrix


class ReplayEmbedder:
    def __init__(self, cassette: Cassette):
        self.cassette = cassette
        self.name = cassette.meta.get("embedder_name", "replay")

    async def embed(self, texts: list[str], cache: bool = True) -> np.ndarray:
        rows = []
        for text in texts:
            vector = self.cassette.vectors.get(text_key(text))
            if vector is None:
                raise CassetteMiss(f"no recorded embedding for {text[:60]!r}")
            rows.append(vector)
        matrix = np.stack(rows).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


def mode() -> Mode:
    value = os.getenv("AGENT_LLM_MODE", "live")
    if value not in ("live", "record", "replay"):
        raise CassetteError(f"AGENT_LLM_MODE must be live, record or replay, not {value!r}")
    return value


@lru_cache(maxsize=1)
def active_cassette() -> Cassette:
    directory = Path(os.getenv("CASSETTE_DIR", "evals/cassettes/default"))
    return Cassette.load(directory) if mode() == "replay" else Cassette(directory)


def reset_active() -> None:
    active_cassette.cache_clear()
