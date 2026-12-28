"""Loaders for Markdown/TXT directories and JSONL document dumps."""

from __future__ import annotations

import json
from pathlib import Path

from .types import Document

_TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
_PDF_SUFFIXES = {".pdf"}


def _title_from_markdown(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
        if stripped:
            break
    return fallback


def load_text_file(path: str | Path, *, doc_id: str | None = None) -> Document:
    """Load a single Markdown or plain-text file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    stem = path.stem
    return Document(
        doc_id=doc_id or stem,
        title=_title_from_markdown(text, stem) if path.suffix.lower() != ".txt" else stem,
        text=text,
        source=str(path),
        metadata={"filename": path.name},
    )


def _load_file(path: Path) -> Document:
    if path.suffix.lower() in _PDF_SUFFIXES:
        # Lazy import keeps PyMuPDF optional: Markdown/TXT/JSONL paths never
        # touch it, and a missing extra only errors when a PDF is requested.
        from .pdf_loader import load_pdf

        return load_pdf(path)
    return load_text_file(path)


def load_corpus(path: str | Path) -> list[Document]:
    """Load every ``.md``/``.txt``/``.pdf`` file under a directory (or a single file).

    PDF files require the optional ``pdf`` extra (PyMuPDF); directories without
    PDFs behave exactly as before.
    """
    path = Path(path)
    if path.is_file():
        return [_load_file(path)]
    if not path.is_dir():
        raise FileNotFoundError(f"corpus path does not exist: {path}")
    documents: list[Document] = []
    for file in sorted(path.rglob("*")):
        if file.is_file() and file.suffix.lower() in _TEXT_SUFFIXES | _PDF_SUFFIXES:
            documents.append(_load_file(file))
    return documents


def load_jsonl(path: str | Path) -> list[Document]:
    """Load documents from JSONL rows with ``doc_id``, ``title`` and ``text``."""
    path = Path(path)
    documents: list[Document] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - error path
                raise ValueError(f"invalid JSON on line {line_no} of {path}") from exc
            if not isinstance(row, dict) or "text" not in row:
                raise ValueError(f"line {line_no} of {path} must be an object with 'text'")
            doc_id = str(row.get("doc_id") or f"doc_{line_no}")
            documents.append(
                Document(
                    doc_id=doc_id,
                    title=str(row.get("title") or doc_id),
                    text=str(row["text"]),
                    source=str(row.get("source") or path),
                    metadata=dict(row.get("metadata") or {}),
                )
            )
    return documents
