"""Text embeddings for dense retrieval, behind a small interface so the model is swappable.

Documents and queries are embedded through separate methods: retrieval models such as BGE are
trained with different input formats for each, and mixing them up quietly lowers quality.
All vectors are float32 and L2-normalized, so cosine similarity is a plain dot product.
"""

from pathlib import Path
from typing import Protocol

import numpy as np
from fastembed import TextEmbedding

from groundwork.config import Settings


class Embedder(Protocol):
    """Anything that turns text into normalized vectors. Tests use a fake implementation."""

    # identifies the vector space; recorded in the index so search can detect a model change
    model_name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages for the index; returns shape ``(len(texts), dim)``."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one search query; returns shape ``(dim,)``."""
        ...


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Return float32 copies of ``vectors`` scaled to unit length (zero rows stay zero)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class FastEmbedder:
    """Local ONNX embedding model via fastembed. The first use downloads the model to a cache."""

    def __init__(
        self,
        model_name: str,
        query_prefix: str = "",
        batch_size: int = 64,
        cache_dir: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.dim = TextEmbedding.get_embedding_size(model_name)
        # fastembed's query_embed embeds queries exactly like passages for most models (BGE
        # included), so the model's query instruction is added here instead
        self._query_prefix = query_prefix
        self._batch_size = batch_size
        # None = fastembed's default (the OS temp dir, which macOS clears)
        self._model = TextEmbedding(model_name, cache_dir=str(cache_dir) if cache_dir else None)

    @classmethod
    def from_settings(cls, settings: Settings) -> "FastEmbedder":
        """Build the configured embedder; ingest and search both use this so they always agree."""
        return cls(
            settings.embedding_model,
            query_prefix=settings.embedding_query_prefix,
            batch_size=settings.embed_batch_size,
            cache_dir=settings.embedding_cache_dir,
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages in batches; returns shape ``(len(texts), dim)``."""
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        vectors = list(self._model.passage_embed(texts, batch_size=self._batch_size))
        return normalize_rows(np.stack(vectors))

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one search query; returns shape ``(dim,)``."""
        (vector,) = self._model.query_embed(self._query_prefix + text)
        return normalize_rows(vector)
