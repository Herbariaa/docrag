from __future__ import annotations

import pytest

pytest.importorskip("faiss")

from docrag.faiss_index import FAISSVectorIndex
from docrag.pipeline import RagPipeline
from docrag.types import Document


def _docs() -> list[Document]:
    return [
        Document(
            doc_id="d1",
            title="RAG 文档",
            source="test",
            text="# 检索\n\nBM25 适合精确词匹配。\n\n# 重排\n\n交叉编码器重排精度更高，但延迟更大。",
        ),
        Document(
            doc_id="d2",
            title="优化文档",
            source="test",
            text="# 组合优化\n\n均值方差优化使用协方差矩阵与预算约束。\n\n# 投影\n\n单纯形投影满足非负与和为 1。",
        ),
    ]


def test_faiss_backend_matches_numpy_backend():
    numpy_pipeline = RagPipeline(index_backend="numpy")
    faiss_pipeline = RagPipeline(index_backend="faiss")
    numpy_pipeline.index(_docs())
    faiss_pipeline.index(_docs())
    for query in ("BM25 精确词匹配", "单纯形投影", "交叉编码器重排"):
        numpy_hits = numpy_pipeline.search(query, top_k=3, mode="vector", rerank=False)
        faiss_hits = faiss_pipeline.search(query, top_k=3, mode="vector", rerank=False)
        assert [h.chunk_id for h in numpy_hits] == [h.chunk_id for h in faiss_hits]


def test_faiss_ivf_index_and_normalization():
    texts = ["alpha beta gamma", "beta delta", "gamma epsilon", "alpha zeta"]
    index = FAISSVectorIndex(index_type="ivf", nlist=2, nprobe=2).fit(texts)
    hits = index.search("alpha", top_k=2)
    assert len(hits) == 2
    assert all(isinstance(i, int) and isinstance(s, float) for i, s in hits)
    assert hits[0][1] >= hits[1][1]


def test_invalid_backend_rejected():
    with pytest.raises(ValueError):
        RagPipeline(index_backend="unknown")
