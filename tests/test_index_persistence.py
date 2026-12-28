from __future__ import annotations

import json
from pathlib import Path

import pytest

from docrag.pipeline import RagPipeline
from docrag.types import Document


def _docs() -> list[Document]:
    return [
        Document(
            doc_id="d1",
            title="风险管理",
            source="unit",
            text="# 最大回撤\n\n最大回撤衡量历史高点到随后低点的最大跌幅，计算时先维护滚动最高净值。\n",
        ),
        Document(
            doc_id="d2",
            title="估值",
            source="unit",
            text="# 现金流折现\n\n现金流折现法把未来自由现金流按加权平均资本成本折现。\n",
            metadata={"committee": "valuation"},
        ),
    ]


def test_save_and_load_index_roundtrip_preserves_chunks_metadata_and_ranking(tmp_path: Path) -> None:
    pipeline = RagPipeline(top_k=3, max_chars=300, overlap=20)
    pipeline.index(_docs())
    path = tmp_path / "nested" / "index.json"
    pipeline.save_index(path)
    assert path.exists()
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["format_version"] == 1
    assert raw["config"]["top_k"] == 3 and raw["config"]["embedder_dim"] == 2048
    assert len(raw["chunks"]) == len(pipeline.chunks)
    assert raw["chunks"][-1]["metadata"] == {"committee": "valuation"}

    loaded = RagPipeline.load_index(path)
    assert [c.to_dict() for c in loaded.chunks] == [c.to_dict() for c in pipeline.chunks]
    for query in ("最大回撤如何计算", "加权平均资本成本", "现金流"):
        before = pipeline.search(query, top_k=3, rerank=True)
        after = loaded.search(query, top_k=3, rerank=True)
        assert [h.chunk_id for h in after] == [h.chunk_id for h in before]
        assert [round(h.score, 6) for h in after] == [round(h.score, 6) for h in before]


def test_load_index_rejects_unknown_format(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"format_version": 999, "chunks": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="format_version"):
        RagPipeline.load_index(path)
