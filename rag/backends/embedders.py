"""Embedder backends.

- HashEmbedder: deterministic, dependency-free, used for tests.
- SentenceTransformerEmbedder: local model via sentence-transformers.
- OpenAIEmbedder: OpenAI embeddings API.
- AzureOpenAIEmbedder: Azure OpenAI embeddings.
- VoyageEmbedder: Voyage AI (Anthropic's recommended embedding partner).
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

from ..interfaces import Embedder


class HashEmbedder(Embedder):
    """Deterministic embedder using token hashing. Used for tests."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = text.lower().split()
        if not tokens:
            return vec
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            for i in range(self._dim):
                bit = (h >> (i * 3)) & 0xFF
                vec[i] += (bit - 128) / 128.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


class SentenceTransformerEmbedder(Embedder):  # pragma: no cover
    """Wraps sentence-transformers. Imported lazily."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            ) from e
        self._model: Any = SentenceTransformer(model_name)
        self._dim = self._model.get_sentence_embedding_dimension()

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vecs]


class OpenAIEmbedder(Embedder):  # pragma: no cover
    """OpenAI embeddings API. Defaults to text-embedding-3-small."""

    _DIMS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("openai not installed. pip install openai") from e
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client: Any = OpenAI(**kwargs)
        self.model = model
        self._dim = self._DIMS.get(model, 1536)

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.embeddings.create(model=self.model, input=texts)
        return [list(d.embedding) for d in resp.data]


class AzureOpenAIEmbedder(Embedder):  # pragma: no cover
    """Azure OpenAI embeddings. Uses deployment name as the model identifier."""

    def __init__(
        self,
        api_key: str,
        endpoint: str,
        deployment: str,
        api_version: str = "2024-02-01",
        dim: int = 1536,
    ) -> None:
        try:
            from openai import AzureOpenAI
        except ImportError as e:
            raise ImportError("openai not installed. pip install openai") from e
        self._client: Any = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
        )
        self.deployment = deployment
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.embeddings.create(model=self.deployment, input=texts)
        return [list(d.embedding) for d in resp.data]


class VoyageEmbedder(Embedder):  # pragma: no cover
    """Voyage AI embeddings — Anthropic's recommended embedding partner."""

    _DIMS = {
        "voyage-3": 1024,
        "voyage-3-lite": 512,
        "voyage-large-2": 1536,
    }

    def __init__(self, api_key: str, model: str = "voyage-3") -> None:
        try:
            import voyageai
        except ImportError as e:
            raise ImportError("voyageai not installed. pip install voyageai") from e
        self._client: Any = voyageai.Client(api_key=api_key)
        self.model = model
        self._dim = self._DIMS.get(model, 1024)

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.embed(texts=texts, model=self.model)
        return [list(v) for v in resp.embeddings]
