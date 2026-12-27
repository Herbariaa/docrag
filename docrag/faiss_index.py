"""Optional FAISS-backed vector index for docrag.

Install the extra with ``pip install -e ".[faiss]"``.  The index implements the
same ``fit(texts)`` / ``search(query, top_k)`` interface as ``VectorIndex`` so
``HybridRetriever`` can switch backends without changing retrieval logic.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .embedding import HashingEmbedder


def _require_faiss() -> Any:
    try:
        import faiss  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "faiss 未安装。请执行 `pip install -e '.[faiss]'` 或安装 faiss-cpu。"
        ) from exc
    return faiss


class FAISSVectorIndex:
    """Cosine-similarity index backed by FAISS ``IndexFlatIP`` / ``IndexIVFFlat``."""

    def __init__(
        self,
        embedder: HashingEmbedder | None = None,
        *,
        index_type: str = "flat",
        nlist: int = 16,
        nprobe: int = 8,
    ) -> None:
        if index_type not in {"flat", "ivf"}:
            raise ValueError("index_type 只能是 flat 或 ivf")
        self.embedder = embedder or HashingEmbedder()
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self._index: Any = None
        self._dim = 0
        self._count = 0

    def fit(self, texts: list[str]) -> "FAISSVectorIndex":
        faiss = _require_faiss()
        self.embedder.fit(texts)
        matrix = np.asarray(self.embedder.embed(texts), dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.size == 0:
            self._count = 0
            return self
        faiss.normalize_L2(matrix)
        self._dim = matrix.shape[1]
        if self.index_type == "ivf":
            quantizer = faiss.IndexFlatIP(self._dim)
            index = faiss.IndexIVFFlat(quantizer, self._dim, min(self.nlist, len(texts)), faiss.METRIC_INNER_PRODUCT)
            index.train(matrix)
            index.nprobe = max(1, min(self.nprobe, min(self.nlist, len(texts))))
        else:
            index = faiss.IndexFlatIP(self._dim)
        index.add(matrix)
        self._index = index
        self._count = len(texts)
        return self

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        faiss = _require_faiss()
        if self._index is None:
            raise RuntimeError("FAISSVectorIndex.fit() must be called before search()")
        if self._count == 0 or top_k <= 0:
            return []
        vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(vector)
        scores, indices = self._index.search(vector, min(top_k, self._count))
        return [
            (int(index), float(score))
            for index, score in zip(indices[0], scores[0])
            if int(index) >= 0 and float(score) > 0.0
        ]
