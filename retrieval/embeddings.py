import hashlib
import os
import zlib
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from retrieval.text import normalize

CACHE_DIR = Path(os.getenv("EMBEDDING_CACHE_DIR", ".cache/embeddings"))


class EmbeddingError(Exception):
    pass


class Embedder(Protocol):
    name: str

    async def embed(self, texts: list[str], cache: bool = True) -> np.ndarray: ...


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HashingEmbedder:
    def __init__(self, dim: int = 4096, ngram_range: tuple[int, int] = (3, 5)):
        self.dim = dim
        self.ngram_range = ngram_range
        self.name = f"hashing-char{ngram_range[0]}{ngram_range[1]}-{dim}"

    def _features(self, text: str) -> list[str]:
        words = normalize(text).split()
        grams = []
        lo, hi = self.ngram_range
        for word in words:
            padded = f"<{word}>"
            for n in range(lo, hi + 1):
                grams += [padded[i : i + n] for i in range(max(1, len(padded) - n + 1))]
        return grams + [f"w:{w}" for w in words]

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature in self._features(text):
            h = zlib.crc32(feature.encode("utf-8"))
            vec[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return vec

    async def embed(self, texts: list[str], cache: bool = True) -> np.ndarray:
        return _unit_rows(np.stack([self._vector(t) for t in texts]))


class OllamaEmbedder:
    def __init__(self, model: str = "bge-m3", base_url: str | None = None, batch_size: int = 16, cache: bool = True):
        self.model = model
        self.name = f"ollama/{model}"
        self.base_url = (base_url or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.batch_size = batch_size
        self.cache_path = CACHE_DIR / f"{model.replace(':', '_').replace('/', '_')}.npz" if cache else None
        self._cache: dict[str, np.ndarray] = {}
        if self.cache_path and self.cache_path.exists():
            with np.load(self.cache_path) as stored:
                self._cache = {k: stored[k] for k in stored.files}

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    async def _request(self, batch: list[str]) -> list[list[float]]:
        try:
            async with httpx.AsyncClient(timeout=120) as http:
                response = await http.post(f"{self.base_url}/api/embed", json={"model": self.model, "input": batch})
                response.raise_for_status()
                return response.json()["embeddings"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise EmbeddingError(f"{self.name}: {type(exc).__name__}: {exc}") from exc

    async def embed(self, texts: list[str], cache: bool = True) -> np.ndarray:
        if not cache:
            return _unit_rows(np.asarray(await self._request(texts), dtype=np.float32))
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self._cache]
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            for text, vector in zip(batch, await self._request(batch), strict=True):
                self._cache[self._key(text)] = np.asarray(vector, dtype=np.float32)
        if missing and self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.cache_path, **self._cache)
        return _unit_rows(np.stack([self._cache[self._key(t)] for t in texts]))


def make_embedder(spec: str) -> Embedder:
    if spec == "hashing":
        return HashingEmbedder()
    if spec.startswith("ollama:"):
        return OllamaEmbedder(spec.split(":", 1)[1])
    raise ValueError(f"unknown embedder {spec!r}; use 'hashing' or 'ollama:<model>'")
