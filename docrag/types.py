"""Core data types shared by loaders, indexing and the RAG pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    """A raw document before chunking."""

    doc_id: str
    title: str
    text: str
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    """A retrieval unit produced by a chunker."""

    chunk_id: str
    doc_id: str
    title: str
    heading_path: str
    text: str
    ordinal: int
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(**data)


@dataclass(slots=True)
class SearchHit:
    """One retrieved chunk with its scores."""

    chunk_id: str
    doc_id: str
    title: str
    heading_path: str
    text: str
    score: float
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    retriever_scores: dict[str, float] = field(default_factory=dict)
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Citation:
    """A numbered source citation attached to an answer."""

    index: int
    chunk_id: str
    doc_id: str
    title: str
    heading_path: str
    score: float
    text: str
    # PDF / layout provenance (all optional so existing citations are unchanged).
    page: int | None = None
    bbox: list[float] | None = None
    block_type: str | None = None
    caption: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Answer:
    """Result of :meth:`docrag.pipeline.RagPipeline.answer`."""

    query: str
    answer: str
    mode: str
    citations: list[Citation] = field(default_factory=list)
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "mode": self.mode,
            "citations": [c.to_dict() for c in self.citations],
            "latency_ms": self.latency_ms,
        }
