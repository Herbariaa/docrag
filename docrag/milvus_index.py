"""Optional Milvus-backed dense vector index for docrag.

Install the extra with ``pip install -e ".[milvus]"`` and start a Milvus
instance (see ``docker-compose.milvus.yml``).  The adapter implements the same
``fit(texts)`` / ``search(query, top_k)`` contract as the in-memory
``VectorIndex``; vectors are L2-normalised and compared with inner product so
scores equal cosine similarity.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from .embedding import HashingEmbedder


def _require_pymilvus() -> Any:
    try:
        from pymilvus import MilvusClient  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "pymilvus 未安装。请执行 `pip install -e '.[milvus]'` 或安装 pymilvus。"
        ) from exc
    return MilvusClient


class MilvusVectorIndex:
    """Dense vector index stored in a Milvus collection.

    ``client`` can be injected for tests or for sharing an existing
    ``MilvusClient``.  Without it, the adapter connects lazily on ``fit``.
    ``fit`` replaces the target collection so repeated indexing is idempotent.
    """

    def __init__(
        self,
        embedder: HashingEmbedder | None = None,
        *,
        uri: str | None = None,
        token: str | None = None,
        collection_name: str = "docrag_chunks",
        client: Any | None = None,
    ) -> None:
        if not collection_name:
            raise ValueError("collection_name must not be empty")
        self.embedder = embedder or HashingEmbedder()
        self.uri = uri or os.environ.get("DOCRAG_MILVUS_URI", "http://127.0.0.1:19530")
        self.token = token if token is not None else os.environ.get("DOCRAG_MILVUS_TOKEN", "")
        self.collection_name = collection_name
        self._client = client
        self._owns_client = client is None
        self._ready = False
        self._count = 0
        self._dim = 0

    def _get_client(self) -> Any:
        if self._client is None:
            client_cls = _require_pymilvus()
            if self.token:
                self._client = client_cls(uri=self.uri, token=self.token)
            else:
                self._client = client_cls(uri=self.uri)
        return self._client

    def fit(self, texts: list[str]) -> "MilvusVectorIndex":
        self.embedder.fit(texts)
        matrix = np.asarray(self.embedder.embed(texts), dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1) if len(texts) else matrix.reshape(0, self.embedder.dim_)
        self._count = len(texts)
        if self._count == 0:
            self._ready = True
            return self
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        matrix = matrix / norms
        self._dim = int(matrix.shape[1])
        client = self._get_client()
        if client.has_collection(collection_name=self.collection_name):
            client.drop_collection(collection_name=self.collection_name)
        client.create_collection(
            collection_name=self.collection_name,
            dimension=self._dim,
            primary_field_name="id",
            id_type="int",
            vector_field_name="vector",
            metric_type="IP",
            auto_id=False,
        )
        rows = [{"id": i, "vector": row.tolist()} for i, row in enumerate(matrix)]
        client.insert(collection_name=self.collection_name, data=rows)
        self._ready = True
        return self

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self._ready:
            raise RuntimeError("MilvusVectorIndex.fit() must be called before search()")
        if self._count == 0 or top_k <= 0:
            return []
        query_vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32).reshape(1, -1)
        norm = float(np.linalg.norm(query_vector))
        if norm > 0.0:
            query_vector = query_vector / norm
        client = self._get_client()
        results = client.search(
            collection_name=self.collection_name,
            data=[query_vector[0].tolist()],
            anns_field="vector",
            limit=min(top_k, self._count),
            search_params={"metric_type": "IP", "params": {}},
            output_fields=["id"],
        )
        raw_hits = results[0] if results else []
        hits: list[tuple[int, float]] = []
        for item in raw_hits:
            if not isinstance(item, dict):
                item = {"id": getattr(item, "id", None), "distance": getattr(item, "distance", None)}
            hit_id = item.get("id")
            score = item.get("distance", item.get("score"))
            if hit_id is None or score is None:
                continue
            score = float(score)
            if score > 0.0:
                hits.append((int(hit_id), score))
        return hits[:top_k]

    def close(self) -> None:
        if self._client is not None and self._owns_client and hasattr(self._client, "close"):
            self._client.close()
        self._client = None
        self._ready = False
