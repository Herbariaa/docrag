"""Optional neural embedders and rerankers backed by sentence-transformers.

The base ``docrag`` install stays dependency-free (numpy only).  Install the
optional extra to use these classes::

    pip install -e ".[neural]"

Both classes keep the same duck-typed interfaces as the offline baselines
(``fit / embed / embed_query`` and ``rerank``), so the retrieval pipeline and
evaluation harness do not need to change.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

import numpy as np

from .types import SearchHit

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"


def _require_sentence_transformers() -> Any:
    try:
        import sentence_transformers  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "sentence-transformers 未安装。请执行 `pip install -e '.[neural]'` "
            "或手动安装 sentence-transformers / torch。"
        ) from exc
    return sentence_transformers


class SentenceTransformerEmbedder:
    """Dense embeddings from a sentence-transformers model.

    ``fit`` is a no-op that loads the model; ``embed`` L2-normalises vectors so
    the existing cosine ``VectorIndex`` works unchanged.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        device: str | None = None,
        batch_size: int = 32,
        normalize: bool = True,
        query_prompt: str | None = None,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize = normalize
        self.query_prompt = query_prompt
        self._model = model
        self._fitted = model is not None

    def _load(self) -> Any:
        if self._model is None:
            st = _require_sentence_transformers()
            kwargs: dict[str, Any] = {}
            if self.device:
                kwargs["device"] = self.device
            self._model = st.SentenceTransformer(self.model_name, **kwargs)
        return self._model

    def fit(self, texts: Iterable[str]) -> "SentenceTransformerEmbedder":
        self._load()
        self._fitted = True
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("SentenceTransformerEmbedder.fit() must be called before embed()")
        vectors = self._load().encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return matrix

    def embed_query(self, query: str) -> np.ndarray:
        text = f"{self.query_prompt}{query}" if self.query_prompt else query
        return self.embed([text])[0]


class CrossEncoderReranker:
    """Second-stage reranker using a sentence-transformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        device: str | None = None,
        batch_size: int = 16,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = model

    def _load(self) -> Any:
        if self._model is None:
            st = _require_sentence_transformers()
            kwargs: dict[str, Any] = {}
            if self.device:
                kwargs["device"] = self.device
            self._model = st.CrossEncoder(self.model_name, **kwargs)
        return self._model

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        pairs = [(query, hit.text) for hit in hits]
        scores = np.asarray(
            self._load().predict(pairs, batch_size=self.batch_size, show_progress_bar=False),
            dtype=np.float64,
        ).reshape(-1)
        rescored = [
            replace(hit, rerank_score=float(score)) for hit, score in zip(hits, scores)
        ]
        rescored.sort(key=lambda hit: (hit.rerank_score or 0.0, hit.score), reverse=True)
        return rescored[:top_k]
