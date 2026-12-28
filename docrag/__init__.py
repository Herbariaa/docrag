"""docrag: a small, evaluable, citation-first RAG toolkit for Chinese documents."""

from .types import Chunk, Document, SearchHit, Answer, Citation
from .pipeline import RagPipeline
from .neural import CrossEncoderReranker, SentenceTransformerEmbedder

__all__ = [
    "Answer",
    "Chunk",
    "Citation",
    "CrossEncoderReranker",
    "Document",
    "RagPipeline",
    "SentenceTransformerEmbedder",
    "SearchHit",
]
__version__ = "0.4.0"
