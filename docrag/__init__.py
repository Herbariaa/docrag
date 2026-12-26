"""docrag: a small, evaluable, citation-first RAG toolkit for Chinese documents."""

from .types import Chunk, Document, SearchHit, Answer, Citation
from .pipeline import RagPipeline

__all__ = [
    "Answer",
    "Chunk",
    "Citation",
    "Document",
    "RagPipeline",
    "SearchHit",
]
__version__ = "0.1.0"
