from __future__ import annotations

import numpy as np

from docrag.neural import CrossEncoderReranker, SentenceTransformerEmbedder
from docrag.pipeline import RagPipeline
from docrag.types import Chunk, SearchHit


class _FakeSentenceTransformer:
    def __init__(self) -> None:
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        rows = []
        for text in texts:
            # tiny deterministic 2-d embedding: [len, first char code]
            rows.append([float(len(text) % 7 + 1), float((ord(text[0]) % 11) + 1)])
        return np.asarray(rows, dtype=np.float32)


class _FakeCrossEncoder:
    def __init__(self) -> None:
        self.calls = []

    def predict(self, pairs, **kwargs):
        self.calls.append(list(pairs))
        return [float(len(answer)) for _, answer in pairs]


def test_sentence_transformer_embedder_interfaces_and_query_prompt():
    model = _FakeSentenceTransformer()
    embedder = SentenceTransformerEmbedder(model=model, query_prompt="query: ")
    assert embedder.fit(["a", "b"]) is embedder
    matrix = embedder.embed(["abc", "de"])
    assert matrix.shape == (2, 2)
    vector = embedder.embed_query("hello")
    assert vector.shape == (2,)
    assert model.calls[-1] == ["query: hello"]


def test_cross_encoder_reranker_orders_by_model_scores():
    hits = [
        SearchHit("a#0", "a", "A", "", "short", 0.5),
        SearchHit("b#0", "b", "B", "", "a much longer answer", 0.4),
        SearchHit("c#0", "c", "C", "", "mid length", 0.3),
    ]
    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())
    ranked = reranker.rerank("question", hits, top_k=2)
    assert [hit.chunk_id for hit in ranked] == ["b#0", "c#0"]
    assert ranked[0].rerank_score == float(len("a much longer answer"))
    assert reranker.rerank("question", [], top_k=3) == []


def test_pipeline_accepts_neural_embedder_and_reranker():
    chunks = [
        Chunk("d#0", "d", "Doc", "A", "alpha beta", 0),
        Chunk("d#1", "d", "Doc", "B", "gamma delta epsilon", 1),
    ]
    embedder = SentenceTransformerEmbedder(model=_FakeSentenceTransformer())
    reranker = CrossEncoderReranker(model=_FakeCrossEncoder())
    pipeline = RagPipeline(embedder=embedder, reranker=reranker)
    # index with a fake document that produces the same chunks is not needed:
    from docrag.index import HybridRetriever

    retriever = HybridRetriever(chunks, embedder=embedder, reranker=reranker)
    hits = retriever.search("gamma", top_k=2, mode="hybrid", rerank=True)
    assert hits and hits[0].rerank_score is not None
