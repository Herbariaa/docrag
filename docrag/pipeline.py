"""End-to-end RAG pipeline: chunk → index → hybrid retrieve → answer with citations."""

from __future__ import annotations

import time
from typing import Iterable

from .chunking import chunk_documents
from .embedding import HashingEmbedder
from .index import HybridRetriever, LexicalReranker
from .llm import LLMError, OpenAICompatibleLLM
from .text import normalize_text, split_sentences, tokenize
from .types import Answer, Chunk, Citation, Document, SearchHit

_SYSTEM_PROMPT = (
    "你是一个严谨的企业知识库问答助手。只能依据用户提供的编号资料回答问题；"
    "每个事实性结论后面必须用 [编号] 标注来源；资料不足时明确回答“无法从当前资料确认”，"
    "不要使用资料之外的知识。回答保持简洁，先给结论，再给依据。"
)


class RagPipeline:
    """A compact, inspectable RAG pipeline with an offline fallback."""

    def __init__(
        self,
        *,
        embedder: HashingEmbedder | None = None,
        reranker: LexicalReranker | None = None,
        llm: OpenAICompatibleLLM | None = None,
        top_k: int = 5,
        max_chars: int = 420,
        overlap: int = 60,
        index_backend: str = "numpy",
    ) -> None:
        if index_backend not in {"numpy", "faiss"}:
            raise ValueError("index_backend 只能是 numpy 或 faiss")
        self.embedder = embedder or HashingEmbedder()
        self.reranker = reranker or LexicalReranker()
        self.llm = llm
        self.index_backend = index_backend
        self.top_k = top_k
        self.max_chars = max_chars
        self.overlap = overlap
        self.retriever: HybridRetriever | None = None

    # ------------------------------------------------------------------ index
    def index(self, documents: Iterable[Document]) -> int:
        chunks = chunk_documents(
            list(documents), max_chars=self.max_chars, overlap=self.overlap
        )
        self.retriever = HybridRetriever(
            chunks,
            embedder=self.embedder,
            reranker=self.reranker,
            index_backend=self.index_backend,
        )
        return len(chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return self.retriever.chunks if self.retriever else []

    def _require_retriever(self) -> HybridRetriever:
        if self.retriever is None:
            raise RuntimeError("RagPipeline.index() must be called before searching")
        return self.retriever

    # ----------------------------------------------------------------- search
    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: str = "hybrid",
        rerank: bool = True,
    ) -> list[SearchHit]:
        retriever = self._require_retriever()
        return retriever.search(
            query, top_k=top_k or self.top_k, mode=mode, rerank=rerank
        )

    # ----------------------------------------------------------------- answer
    def _citations(self, hits: list[SearchHit]) -> list[Citation]:
        return [
            Citation(
                index=rank,
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                title=hit.title,
                heading_path=hit.heading_path,
                score=hit.score if hit.rerank_score is None else hit.rerank_score,
                text=hit.text,
            )
            for rank, hit in enumerate(hits, start=1)
        ]

    def _extractive_answer(self, query: str, hits: list[SearchHit]) -> str:
        query_tokens = set(tokenize(query))
        best: tuple[float, int, str] | None = None
        for rank, hit in enumerate(hits[:3], start=1):
            for sentence in split_sentences(hit.text):
                tokens = set(tokenize(sentence))
                overlap = len(query_tokens & tokens) / max(1, len(query_tokens))
                exact = 1.0 if normalize_text(query).strip() in normalize_text(sentence) else 0.0
                score = overlap + 0.25 * exact
                if best is None or score > best[0]:
                    best = (score, rank, sentence)
        if best is None:
            return ""
        _, rank, sentence = best
        return f"根据资料：{sentence} [{rank}]"

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: str = "hybrid",
        rerank: bool = True,
        use_llm: bool = True,
    ) -> Answer:
        started = time.perf_counter()
        hits = self.search(query, top_k=top_k, mode=mode, rerank=rerank)
        if not hits:
            return Answer(
                query=query,
                answer="当前知识库中没有检索到相关资料，无法回答该问题。",
                mode="no-answer",
                citations=[],
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
            )
        citations = self._citations(hits)
        if use_llm and self.llm is not None:
            try:
                context = "\n\n".join(
                    f"[{c.index}] 《{c.title}》 {c.heading_path}\n{c.text}" for c in citations
                )
                user = f"资料：\n{context}\n\n问题：{query}\n\n请依据资料作答，并用 [编号] 标注引用。"
                text = self.llm.generate(system=_SYSTEM_PROMPT, user=user)
                return Answer(
                    query=query,
                    answer=text,
                    mode="llm",
                    citations=citations,
                    latency_ms=round((time.perf_counter() - started) * 1000, 3),
                )
            except LLMError:
                pass  # Graceful degradation to the offline extractive answer.
        return Answer(
            query=query,
            answer=self._extractive_answer(query, hits),
            mode="extractive",
            citations=citations,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
        )
