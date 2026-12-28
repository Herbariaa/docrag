from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from docrag.milvus_index import MilvusVectorIndex
from docrag.pipeline import RagPipeline
from docrag.types import Document


class FakeMilvusClient:
    """In-memory stand-in for the small subset of pymilvus MilvusClient used by the adapter."""

    def __init__(self, *, uri: str = "", token: str | None = None) -> None:
        self.uri = uri
        self.token = token
        self.collections: dict[str, dict] = {}

    def has_collection(self, *, collection_name: str) -> bool:
        return collection_name in self.collections

    def drop_collection(self, *, collection_name: str) -> None:
        self.collections.pop(collection_name, None)

    def create_collection(
        self,
        *,
        collection_name: str,
        dimension: int,
        primary_field_name: str,
        id_type: str,
        vector_field_name: str,
        metric_type: str,
        auto_id: bool,
    ) -> None:
        assert primary_field_name == "id" and id_type == "int" and auto_id is False
        assert vector_field_name == "vector" and metric_type == "IP"
        self.collections[collection_name] = {"dimension": dimension, "rows": {}}

    def insert(self, *, collection_name: str, data: list[dict]) -> None:
        rows = self.collections[collection_name]["rows"]
        for item in data:
            rows[int(item["id"])] = np.asarray(item["vector"], dtype=np.float32)

    def search(
        self,
        *,
        collection_name: str,
        data: list[list[float]],
        anns_field: str,
        limit: int,
        search_params: dict,
        output_fields: list[str],
    ) -> list[list[dict]]:
        assert anns_field == "vector" and search_params["metric_type"] == "IP"
        rows = self.collections[collection_name]["rows"]
        query = np.asarray(data[0], dtype=np.float32)
        scores = sorted(
            ((float(np.dot(vector, query)), i) for i, vector in rows.items()),
            reverse=True,
        )
        return [[{"id": i, "distance": score} for score, i in scores[:limit]]]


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


def test_milvus_pipeline_matches_numpy_vector_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pymilvus", SimpleNamespace(MilvusClient=FakeMilvusClient))
    numpy_pipeline = RagPipeline(index_backend="numpy")
    milvus_pipeline = RagPipeline(index_backend="milvus", milvus_collection="test_chunks")
    numpy_pipeline.index(_docs())
    milvus_pipeline.index(_docs())
    for query in ("BM25 精确词匹配", "单纯形投影", "交叉编码器重排"):
        numpy_hits = numpy_pipeline.search(query, top_k=3, mode="vector", rerank=False)
        milvus_hits = milvus_pipeline.search(query, top_k=3, mode="vector", rerank=False)
        assert [h.chunk_id for h in numpy_hits] == [h.chunk_id for h in milvus_hits]


def test_milvus_adapter_fit_search_contract_and_replacement() -> None:
    client = FakeMilvusClient()
    adapter = MilvusVectorIndex(client=client, collection_name="docs").fit(
        ["alpha beta gamma", "beta delta", "gamma epsilon", "alpha zeta"]
    )
    assert adapter._count == 4 and adapter._dim == 2048
    hits = adapter.search("alpha", top_k=2)
    assert len(hits) == 2
    assert all(isinstance(i, int) and isinstance(s, float) for i, s in hits)
    assert hits[0][1] >= hits[1][1]
    adapter.fit(["only one"])
    assert len(client.collections["docs"]["rows"]) == 1
    assert adapter.search("only", top_k=5)[0][0] == 0


def test_milvus_adapter_requires_fit_and_validates_empty_name() -> None:
    with pytest.raises(ValueError):
        MilvusVectorIndex(collection_name="")
    adapter = MilvusVectorIndex(client=FakeMilvusClient())
    with pytest.raises(RuntimeError, match="fit\\(\\) must be called"):
        adapter.search("query", top_k=1)


def test_pipeline_rejects_unknown_backend_and_accepts_milvus() -> None:
    with pytest.raises(ValueError):
        RagPipeline(index_backend="unknown")
    pipeline = RagPipeline(index_backend="milvus")
    assert pipeline.milvus_collection == "docrag_chunks"
