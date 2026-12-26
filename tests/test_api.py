from __future__ import annotations

from fastapi.testclient import TestClient

from docrag.api import create_app
from docrag.pipeline import RagPipeline

DOCUMENTS = [
    {
        "doc_id": "risk",
        "title": "风险指标",
        "text": "# 风险指标\n\n## 最大回撤\n最大回撤衡量净值从历史高点到随后低点的最大跌幅。\n\n## 夏普比率\n夏普比率等于超额收益除以波动率。\n",
    }
]


def _client() -> TestClient:
    return TestClient(create_app(RagPipeline()))


def test_healthz_starts_empty() -> None:
    response = _client().get("/healthz")
    assert response.status_code == 200
    assert response.json()["chunks"] == 0


def test_search_before_ingest_returns_409() -> None:
    response = _client().post("/v1/search", json={"query": "最大回撤"})
    assert response.status_code == 409


def test_ingest_search_and_qa_roundtrip() -> None:
    client = _client()
    ingest = client.post("/v1/documents", json={"documents": DOCUMENTS})
    assert ingest.status_code == 200
    assert ingest.json() == {"documents": 1, "chunks": 2}

    search = client.post(
        "/v1/search", json={"query": "最大回撤怎么衡量", "top_k": 2}
    )
    assert search.status_code == 200
    hits = search.json()["hits"]
    assert hits[0]["chunk_id"] == "risk#000"
    assert hits[0]["heading_path"] == "最大回撤"

    qa = client.post(
        "/v1/qa", json={"query": "最大回撤怎么衡量", "top_k": 2, "use_llm": False}
    )
    assert qa.status_code == 200
    payload = qa.json()
    assert payload["mode"] == "extractive"
    assert payload["citations"][0]["chunk_id"] == "risk#000"
    assert "[1]" in payload["answer"]


def test_invalid_request_is_rejected() -> None:
    client = _client()
    assert client.post("/v1/documents", json={"documents": []}).status_code == 422
    assert client.post("/v1/search", json={"query": ""}).status_code == 422
    assert client.post("/v1/search", json={"query": "x", "mode": "dense"}).status_code == 422
