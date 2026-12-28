"""End-to-end RAG pipeline: chunk → index → hybrid retrieve → answer with citations."""

from __future__ import annotations

import time
import json
from pathlib import Path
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
        milvus_uri: str | None = None,
        milvus_token: str | None = None,
        milvus_collection: str = "docrag_chunks",
    ) -> None:
        if index_backend not in {"numpy", "faiss", "milvus"}:
            raise ValueError("index_backend 只能是 numpy、faiss 或 milvus")
        self.embedder = embedder or HashingEmbedder()
        self.reranker = reranker or LexicalReranker()
        self.llm = llm
        self.index_backend = index_backend
        self.milvus_uri = milvus_uri
        self.milvus_token = milvus_token
        self.milvus_collection = milvus_collection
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
            milvus_uri=self.milvus_uri,
            milvus_token=self.milvus_token,
            milvus_collection=self.milvus_collection,
        )
        return len(chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return self.retriever.chunks if self.retriever else []

    def _require_retriever(self) -> HybridRetriever:
        if self.retriever is None:
            raise RuntimeError("RagPipeline.index() must be called before searching")
        return self.retriever

    # ------------------------------------------------------------ persistence
    def save_index(self, path: str | Path) -> None:
        """Persist chunks and non-secret pipeline settings as JSON.

        The saved artifact is portable across backends: loading with the
        default ``numpy`` backend rebuilds BM25 plus hashed vectors fully
        offline, while passing ``index_backend="faiss"`` or ``"milvus"``
        rebuilds the corresponding dense index from the same chunks.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "config": {
                "top_k": self.top_k,
                "max_chars": self.max_chars,
                "overlap": self.overlap,
                "index_backend": self.index_backend,
                "embedder_dim": getattr(self.embedder, "dim", None),
            },
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_index(
        cls,
        path: str | Path,
        *,
        index_backend: str | None = None,
        milvus_uri: str | None = None,
        milvus_token: str | None = None,
        milvus_collection: str = "docrag_chunks",
    ) -> "RagPipeline":
        """Load a JSON index saved by :meth:`save_index`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format_version") != 1:
            raise ValueError("unsupported docrag index format_version")
        config = data.get("config") or {}
        backend = index_backend or config.get("index_backend", "numpy")
        dim = config.get("embedder_dim")
        embedder = HashingEmbedder(dim=dim) if isinstance(dim, int) and dim > 0 else HashingEmbedder()
        pipeline = cls(
            embedder=embedder,
            top_k=int(config.get("top_k", 5)),
            max_chars=int(config.get("max_chars", 420)),
            overlap=int(config.get("overlap", 60)),
            index_backend=backend,
            milvus_uri=milvus_uri,
            milvus_token=milvus_token,
            milvus_collection=milvus_collection,
        )
        chunks = [Chunk.from_dict(item) for item in data.get("chunks", [])]
        pipeline.retriever = HybridRetriever(
            chunks,
            embedder=pipeline.embedder,
            reranker=pipeline.reranker,
            index_backend=backend,
            milvus_uri=pipeline.milvus_uri,
            milvus_token=pipeline.milvus_token,
            milvus_collection=pipeline.milvus_collection,
        )
        return pipeline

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
        citations: list[Citation] = []
        for rank, hit in enumerate(hits, start=1):
            metadata = hit.metadata or {}
            bbox = metadata.get("bbox")
            page = metadata.get("page")
            citations.append(
                Citation(
                    index=rank,
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    title=hit.title,
                    heading_path=hit.heading_path,
                    score=hit.score if hit.rerank_score is None else hit.rerank_score,
                    text=hit.text,
                    page=page if isinstance(page, int) else None,
                    bbox=[float(v) for v in bbox] if isinstance(bbox, (list, tuple)) and len(bbox) == 4 else None,
                    block_type=metadata.get("block_type"),
                    caption=metadata.get("caption"),
                )
            )
        return citations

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
                    f"[{c.index}] 《{c.title}》 {c.heading_path}"
                    f"{f' (第{c.page}页)' if c.page is not None else ''}\n{c.text}"
                    for c in citations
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
