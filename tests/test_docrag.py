from __future__ import annotations

import pytest

from docrag.chunking import chunk_document
from docrag.embedding import HashingEmbedder
from docrag.index import HybridRetriever, LexicalReranker
from docrag.llm import LLMError, OpenAICompatibleLLM
from docrag.pipeline import RagPipeline
from docrag.text import bigrams, tokenize
from docrag.types import Document


def _docs() -> list[Document]:
    return [
        Document(
            doc_id="risk",
            title="风险指标",
            text=(
                "# 风险指标\n\n"
                "## 最大回撤\n最大回撤衡量净值从历史高点到随后低点的最大跌幅。\n\n"
                "## 夏普比率\n夏普比率等于超额收益除以收益波动率。\n"
            ),
        ),
        Document(
            doc_id="valuation",
            title="估值方法",
            text=(
                "# 估值方法\n\n"
                "## 现金流折现法\n现金流折现法将未来自由现金流按加权平均资本成本折现。\n\n"
                "## 可比公司法\n可比公司法比较市盈率和市销率等相对估值倍数。\n"
            ),
        ),
    ]


# --------------------------------------------------------------------- text
def test_tokenize_mixed_language_is_deterministic() -> None:
    tokens = tokenize("私募基金 Private-Equity 的净值")
    assert tokens == tokenize("私募基金 Private-Equity 的净值")
    assert "私募" in tokens and "基金" in tokens
    assert "private-equity" in tokens
    assert "的" not in tokens
    assert bigrams(["a", "b", "c"]) == ["a|b", "b|c"]


# ----------------------------------------------------------------- chunking
def test_chunk_document_keeps_heading_path_and_parent_title() -> None:
    chunks = chunk_document(_docs()[0])
    assert [c.chunk_id for c in chunks] == ["risk#000", "risk#001"]
    assert chunks[0].heading_path == "最大回撤"
    assert chunks[1].heading_path == "夏普比率"
    assert chunks[0].title == "风险指标"


def test_long_section_is_split_with_overlap_and_budget() -> None:
    sentences = "".join(f"这是第{i}句用于测试分块边界的说明文字。" for i in range(40))
    doc = Document(doc_id="long", title="长文档", text=f"# 长文档\n\n## 长章节\n{sentences}")
    chunks = chunk_document(doc, max_chars=120, overlap=30)
    assert len(chunks) > 1
    assert all(len(c.text) <= 120 for c in chunks)
    assert all(c.heading_path == "长章节" for c in chunks)
    # The last whole sentence of one window should reappear in the next one.
    last_sentence = chunks[0].text.rstrip("。").split("。")[-1] + "。"
    assert chunks[1].text.startswith(last_sentence)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_invalid_chunk_parameters_raise() -> None:
    with pytest.raises(ValueError):
        chunk_document(_docs()[0], max_chars=100, overlap=100)


# --------------------------------------------------------------- embeddings
def test_hashing_embedder_is_normalised_and_requires_fit() -> None:
    embedder = HashingEmbedder(dim=256)
    with pytest.raises(RuntimeError):
        embedder.embed(["text"])
    matrix = embedder.fit(["最大回撤", "夏普比率"]).embed(["最大回撤", "夏普比率"])
    assert matrix.shape == (2, 256)
    assert all(abs(float((row**2).sum()) - 1.0) < 1e-5 for row in matrix)
    assert float(matrix[0] @ matrix[1]) < 0.99


# ------------------------------------------------------------------ retrieval
def test_bm25_vector_and_hybrid_return_relevant_first() -> None:
    pipeline = RagPipeline()
    assert pipeline.index(_docs()) == 4
    for mode in ("bm25", "vector", "hybrid"):
        hits = pipeline.search("最大回撤怎么衡量", mode=mode, rerank=False)
        assert hits[0].chunk_id == "risk#000", mode
        assert hits[0].heading_path == "最大回撤"


def test_lexical_reranker_prefers_exact_phrase() -> None:
    pipeline = RagPipeline()
    pipeline.index(_docs())
    candidates = pipeline.search("现金流折现法", rerank=False, top_k=3)
    reranked = LexicalReranker().rerank("现金流折现法", candidates, top_k=1)
    assert reranked[0].heading_path == "现金流折现法"
    assert reranked[0].rerank_score is not None and reranked[0].rerank_score > 0


def test_invalid_mode_raises_and_empty_index_returns_nothing() -> None:
    retriever = HybridRetriever([])
    assert retriever.search("任何问题") == []
    pipeline = RagPipeline()
    pipeline.index(_docs())
    with pytest.raises(ValueError):
        pipeline.search("x", mode="dense")


# -------------------------------------------------------------------- answer
class _FakeLLM:
    def __init__(self, reply: str = "最大回撤是从高点到低点的最大跌幅 [1]。") -> None:
        self.reply = reply
        self.calls: list[dict[str, str]] = []

    def generate(self, *, system: str, user: str) -> str:
        self.calls.append({"system": system, "user": user})
        return self.reply


class _FailingLLM:
    def generate(self, *, system: str, user: str) -> str:
        raise LLMError("timeout")


def test_extractive_answer_includes_citation() -> None:
    pipeline = RagPipeline()
    pipeline.index(_docs())
    answer = pipeline.answer("最大回撤怎么计算", use_llm=False)
    assert answer.mode == "extractive"
    assert "[1]" in answer.answer
    assert answer.citations[0].chunk_id == "risk#000"


def test_llm_answer_is_used_and_falls_back_on_error() -> None:
    llm = _FakeLLM()
    pipeline = RagPipeline(llm=llm)  # type: ignore[arg-type]
    pipeline.index(_docs())
    answer = pipeline.answer("最大回撤是什么")
    assert answer.mode == "llm" and answer.answer.endswith("[1]。")
    assert "资料：" in llm.calls[0]["user"] and "[1]" in llm.calls[0]["user"]

    pipeline.llm = _FailingLLM()  # type: ignore[assignment]
    fallback = pipeline.answer("最大回撤是什么")
    assert fallback.mode == "extractive" and "[1]" in fallback.answer


def test_answer_without_hits_is_explicit() -> None:
    pipeline = RagPipeline()
    pipeline.index(_docs())
    answer = pipeline.answer("zzzz 不存在的主题 qqqq", use_llm=False)
    assert answer.mode in {"no-answer", "extractive"}
    if answer.mode == "no-answer":
        assert answer.citations == []


# ----------------------------------------------------------------------- llm
def test_llm_from_env_requires_base_url_and_model() -> None:
    assert OpenAICompatibleLLM.from_env({}) is None
    assert OpenAICompatibleLLM.from_env({"DOCRAG_LLM_BASE_URL": "http://x"}) is None
    client = OpenAICompatibleLLM.from_env(
        {"DOCRAG_LLM_BASE_URL": "http://x/v1", "DOCRAG_LLM_MODEL": "demo"}
    )
    assert client is not None and client.base_url == "http://x/v1"
