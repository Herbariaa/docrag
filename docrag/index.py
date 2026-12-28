"""Sparse, dense and hybrid retrieval with an optional lexical reranker."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .embedding import HashingEmbedder
from .text import bigrams, normalize_text, tokenize
from .types import Chunk, SearchHit


def _hit_from_chunk(
    chunk: Chunk,
    score: float,
    retriever_scores: dict[str, float] | None = None,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=chunk.title,
        heading_path=chunk.heading_path,
        text=chunk.text,
        score=float(score),
        source=chunk.source,
        metadata=dict(chunk.metadata),
        retriever_scores=retriever_scores or {},
    )


class BM25Index:
    """Okapi BM25 over pre-tokenised documents."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0 <= b <= 1:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[dict[str, int]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl = 0.0

    def fit(self, tokenized_docs: list[list[str]]) -> "BM25Index":
        self._doc_freqs = []
        self._doc_lens = []
        document_frequency: dict[str, int] = {}
        for tokens in tokenized_docs:
            frequencies: dict[str, int] = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            self._doc_freqs.append(frequencies)
            self._doc_lens.append(len(tokens))
            for token in frequencies:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        n_docs = len(tokenized_docs)
        self._avgdl = sum(self._doc_lens) / n_docs if n_docs else 0.0
        self._idf = {
            token: math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for token, df in document_frequency.items()
        }
        return self

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        result = np.zeros(len(self._doc_freqs), dtype=np.float64)
        if not self._doc_freqs or not query_tokens or self._avgdl == 0:
            return result
        for term in dict.fromkeys(query_tokens):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for doc_index, frequencies in enumerate(self._doc_freqs):
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                norm = 1.0 - self.b + self.b * self._doc_lens[doc_index] / self._avgdl
                result[doc_index] += idf * frequency * (self.k1 + 1.0) / (
                    frequency + self.k1 * norm
                )
        return result

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        scores = self.scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0.0]


class VectorIndex:
    """Cosine similarity search over L2-normalised dense vectors."""

    def __init__(self, embedder: HashingEmbedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self._matrix: np.ndarray | None = None

    def fit(self, texts: list[str]) -> "VectorIndex":
        self.embedder.fit(texts)
        self._matrix = self.embedder.embed(texts)
        return self

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if self._matrix is None:
            raise RuntimeError("VectorIndex.fit() must be called before search()")
        if self._matrix.shape[0] == 0:
            return []
        query_vector = self.embedder.embed_query(query)
        scores = self._matrix @ query_vector
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(int(i), float(scores[i])) for i in order if float(scores[i]) > 0.0]


class LexicalReranker:
    """Second-stage reranker combining query-term coverage and phrase signals.

    It is a transparent baseline, not a cross-encoder.  The interface
    (:meth:`rerank`) is the same one a neural reranker would expose.
    """

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self.weights = {
            "term_coverage": 0.42,
            "bigram_coverage": 0.28,
            "heading_coverage": 0.18,
            "exact_phrase": 0.12,
        }
        if weights:
            self.weights.update(weights)

    def score(self, query: str, hit: SearchHit) -> float:
        q_tokens = tokenize(query)
        if not q_tokens:
            return 0.0
        q_set = set(q_tokens)
        q_bigrams = set(bigrams(q_tokens))
        haystack = normalize_text(f"{hit.title} {hit.heading_path} {hit.text}")
        h_tokens = tokenize(haystack)
        h_set = set(h_tokens)
        h_bigrams = set(bigrams(h_tokens))
        heading_set = set(tokenize(f"{hit.title} {hit.heading_path}"))

        term_coverage = len(q_set & h_set) / len(q_set)
        bigram_coverage = len(q_bigrams & h_bigrams) / len(q_bigrams) if q_bigrams else term_coverage
        heading_coverage = len(q_set & heading_set) / len(q_set)
        compact_query = "".join(normalize_text(query).split())
        compact_haystack = "".join(haystack.split())
        exact_phrase = 1.0 if compact_query and compact_query in compact_haystack else 0.0
        return (
            self.weights["term_coverage"] * term_coverage
            + self.weights["bigram_coverage"] * bigram_coverage
            + self.weights["heading_coverage"] * heading_coverage
            + self.weights["exact_phrase"] * exact_phrase
        )

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        rescored = [
            replace(hit, rerank_score=self.score(query, hit))
            for hit in hits
        ]
        rescored.sort(key=lambda h: (h.rerank_score or 0.0, h.score), reverse=True)
        return rescored[:top_k]


class HybridRetriever:
    """BM25 + hashing embeddings fused with Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        embedder: HashingEmbedder | None = None,
        reranker: LexicalReranker | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        index_backend: str = "numpy",
        milvus_uri: str | None = None,
        milvus_token: str | None = None,
        milvus_collection: str = "docrag_chunks",
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.chunks = list(chunks)
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.reranker = reranker or LexicalReranker()
        # Heading path is part of the indexed text so section titles are searchable.
        indexed_texts = [
            f"{chunk.title} {chunk.heading_path} {chunk.text}" if chunk.heading_path else f"{chunk.title} {chunk.text}"
            for chunk in self.chunks
        ]
        if index_backend not in {"numpy", "faiss", "milvus"}:
            raise ValueError("index_backend 只能是 numpy、faiss 或 milvus")
        self._bm25 = BM25Index().fit([tokenize(text) for text in indexed_texts])
        if index_backend == "faiss":
            from .faiss_index import FAISSVectorIndex

            self._vector = FAISSVectorIndex(embedder).fit(indexed_texts)
        elif index_backend == "milvus":
            from .milvus_index import MilvusVectorIndex

            self._vector = MilvusVectorIndex(
                embedder,
                uri=milvus_uri,
                token=milvus_token,
                collection_name=milvus_collection,
            ).fit(indexed_texts)
        else:
            self._vector = VectorIndex(embedder).fit(indexed_texts)

    def _hits(self, ranked: list[tuple[int, float]], channel: str) -> list[SearchHit]:
        hits = []
        for index, score in ranked:
            scores = {channel: float(score)}
            hits.append(_hit_from_chunk(self.chunks[index], score, scores))
        return hits

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        rerank: bool = True,
        candidate_k: int | None = None,
    ) -> list[SearchHit]:
        if top_k <= 0:
            return []
        if not self.chunks:
            return []
        if mode not in {"hybrid", "bm25", "vector"}:
            raise ValueError("mode must be one of: hybrid, bm25, vector")
        depth = max(top_k, candidate_k or top_k * 5)

        if mode == "bm25":
            return self._hits(self._bm25.search(query, top_k), "bm25")
        if mode == "vector":
            return self._hits(self._vector.search(query, top_k), "vector")

        lexical = self._bm25.search(query, depth)
        dense = self._vector.search(query, depth)
        fused: dict[int, float] = {}
        channel_scores: dict[int, dict[str, float]] = {}
        for channel, ranked, weight in (
            ("bm25", lexical, self.bm25_weight),
            ("vector", dense, self.vector_weight),
        ):
            for rank, (index, raw_score) in enumerate(ranked, start=1):
                fused[index] = fused.get(index, 0.0) + weight / (self.rrf_k + rank)
                channel_scores.setdefault(index, {})[channel] = float(raw_score)
        ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
        candidates = [
            _hit_from_chunk(self.chunks[index], score, channel_scores.get(index, {}))
            for index, score in ordered[: max(top_k, depth)]
        ]
        if rerank:
            return self.reranker.rerank(query, candidates, top_k)
        return candidates[:top_k]

    def index_size(self) -> int:
        return len(self.chunks)
