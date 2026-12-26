"""FastAPI service exposing ingest, search and cited QA endpoints."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .llm import OpenAICompatibleLLM
from .pipeline import RagPipeline
from .types import Document


class DocumentIn(BaseModel):
    doc_id: str | None = None
    title: str = ""
    text: str = Field(min_length=1)
    source: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["hybrid", "bm25", "vector"] = "hybrid"
    rerank: bool = True


class QARequest(SearchRequest):
    use_llm: bool = True


def create_app(pipeline: RagPipeline | None = None) -> FastAPI:
    """Application factory; tests can inject a preconfigured pipeline."""
    app = FastAPI(
        title="docrag",
        version=__version__,
        description="Structure-aware hybrid retrieval with citation-first QA.",
    )
    if pipeline is None:
        pipeline = RagPipeline(llm=OpenAICompatibleLLM.from_env())
    app.state.pipeline = pipeline

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "chunks": len(app.state.pipeline.chunks)}

    @app.post("/v1/documents")
    def ingest(request: IngestRequest) -> dict[str, int]:
        documents = [
            Document(
                doc_id=item.doc_id or f"doc_{index}",
                title=item.title or item.doc_id or f"文档 {index}",
                text=item.text,
                source=item.source,
                metadata=item.metadata,
            )
            for index, item in enumerate(request.documents, start=1)
        ]
        chunk_count = app.state.pipeline.index(documents)
        return {"documents": len(documents), "chunks": chunk_count}

    @app.post("/v1/search")
    def search(request: SearchRequest) -> dict[str, Any]:
        try:
            hits = app.state.pipeline.search(
                request.query,
                top_k=request.top_k,
                mode=request.mode,
                rerank=request.rerank,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "query": request.query,
            "mode": request.mode,
            "rerank": request.rerank,
            "hits": [hit.to_dict() for hit in hits],
        }

    @app.post("/v1/qa")
    def qa(request: QARequest) -> dict[str, Any]:
        try:
            answer = app.state.pipeline.answer(
                request.query,
                top_k=request.top_k,
                mode=request.mode,
                rerank=request.rerank,
                use_llm=request.use_llm,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return answer.to_dict()

    return app


app = create_app()
