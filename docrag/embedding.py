"""Dependency-free dense baseline: TF-IDF weighted feature hashing.

This is intentionally *not* a neural embedder.  It gives the project a
fully offline, deterministic dense channel so the hybrid retrieval and the
evaluation harness run without model downloads or API keys.  A production
deployment can swap in BGE/M3E embeddings without touching the index design.
"""

from __future__ import annotations

import math
import zlib

import numpy as np

from .text import tokenize


class HashingEmbedder:
    """Sign-hashed TF-IDF vectors over Chinese bigrams and ASCII words."""

    def __init__(self, dim: int = 2048, *, seed: int = 17) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.seed = seed
        self._idf: dict[str, float] = {}
        self._default_idf = 1.0
        self._fitted = False

    def _bucket(self, token: str) -> tuple[int, float]:
        digest = zlib.crc32(f"{self.seed}:{token}".encode("utf-8"))
        index = digest % self.dim
        sign = 1.0 if (zlib.crc32(f"sign:{self.seed}:{token}".encode("utf-8")) & 1) else -1.0
        return index, sign

    def fit(self, texts: list[str]) -> "HashingEmbedder":
        document_frequency: dict[str, int] = {}
        for text in texts:
            for token in set(tokenize(text)):
                document_frequency[token] = document_frequency.get(token, 0) + 1
        n_docs = max(1, len(texts))
        self._idf = {
            token: math.log((1 + n_docs) / (1 + df)) + 1.0
            for token, df in document_frequency.items()
        }
        self._default_idf = math.log(1 + n_docs) + 1.0
        self._fitted = True
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("HashingEmbedder.fit() must be called before embed()")
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[str, int] = {}
            for token in tokenize(text):
                counts[token] = counts.get(token, 0) + 1
            for token, tf in counts.items():
                index, sign = self._bucket(token)
                weight = (1.0 + math.log(tf)) * self._idf.get(token, self._default_idf)
                matrix[row, index] += sign * weight
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return matrix / norms

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([query])[0]

    @property
    def dim_(self) -> int:
        return self.dim
