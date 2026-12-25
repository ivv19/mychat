"""Semantic embedding for memory recall with a deterministic fallback.

When an embedding model is configured (e.g. an Ollama-served model such as
nomic-embed-text or bge-m3 via its OpenAI-compatible /v1/embeddings endpoint)
recall uses real semantic similarity. Without one, a deterministic feature-
hashing vector over CJK bigrams and ASCII words keeps recall working with
zero external dependencies.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import unicodedata

import httpx

logger = logging.getLogger("mychat.memory.embedding")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _tokens(text: str) -> set[str]:
    """Words plus CJK character bigrams, matching the recall tokenizer."""
    tokens: set[str] = set()
    for chunk in _normalize(text).split():
        if chunk.isascii():
            tokens.add(chunk)
        else:
            tokens.add(chunk)
            if len(chunk) >= 2:
                tokens.update(chunk[i : i + 2] for i in range(len(chunk) - 1))
    return tokens


def hashing_embed(text: str, *, dim: int) -> list[float]:
    """Deterministic feature-hashing vector for one text."""
    vec = [0.0] * dim
    for token in _tokens(text):
        digest = hashlib.md5(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(value * value for value in vec))
    if norm > 0.0:
        vec = [value / norm for value in vec]
    return vec


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = math.sumprod(a, b)
    na = math.sqrt(math.sumprod(a, a))
    nb = math.sqrt(math.sumprod(b, b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EmbeddingProvider:
    """Resolves one embedding model, or falls back to deterministic hashing."""

    def __init__(
        self,
        *,
        model: str = "",
        base_url: str = "http://127.0.0.1:11434/v1",
        dim: int = 384,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.model = (model or "").strip()
        self.base_url = (base_url or "").rstrip("/")
        self.dim = dim
        self._client: httpx.AsyncClient | None = None
        self._timeout = httpx.Timeout(timeout_seconds)

    @property
    def enabled(self) -> bool:
        return bool(self.model)

    async def _client_owned(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                trust_env=False,
                follow_redirects=False,
                timeout=self._timeout,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        _, vectors = await self.embed_with_model(texts)
        return vectors

    async def embed_with_model(self, texts: list[str]) -> tuple[str, list[list[float]]]:
        """Identify fallback vectors so they never share a semantic index."""
        if not self.enabled:
            return "hashing", [hashing_embed(text, dim=self.dim) for text in texts]
        if not texts:
            return self.model, []
        try:
            async with httpx.AsyncClient(
                trust_env=False,
                follow_redirects=False,
                timeout=self._timeout,
            ) as client:
                response = await client.post(
                    f"{self.base_url}/embeddings",
                    json={"model": self.model, "input": texts},
                )
                response.raise_for_status()
                data = response.json()
        except Exception as exc:
            logger.warning("embedding request failed; using hashing fallback: %s", exc)
            return "hashing", [hashing_embed(text, dim=self.dim) for text in texts]
        if not isinstance(data, dict):
            return "hashing", [hashing_embed(text, dim=self.dim) for text in texts]
        payload = data.get("data")
        if not isinstance(payload, list):
            return "hashing", [hashing_embed(text, dim=self.dim) for text in texts]
        vectors: list[list[float]] = []
        for item in payload:
            if not isinstance(item, dict):
                return "hashing", [hashing_embed(text, dim=self.dim) for text in texts]
            raw = item.get("embedding")
            if not isinstance(raw, list):
                return "hashing", [hashing_embed(text, dim=self.dim) for text in texts]
            try:
                vector = [float(value) for value in raw]
            except (TypeError, ValueError, OverflowError):
                return "hashing", [hashing_embed(text, dim=self.dim) for text in texts]
            if not vector or not all(math.isfinite(value) for value in vector):
                return "hashing", [hashing_embed(text, dim=self.dim) for text in texts]
            vectors.append(vector)
        if len(vectors) != len(texts):
            return "hashing", [hashing_embed(text, dim=self.dim) for text in texts]
        return self.model, vectors
