"""Structure-aware Markdown chunking.

Headings define semantic boundaries.  A section that is longer than
``max_chars`` is split into overlapping windows on sentence boundaries so a
single chunk never mixes unrelated sections.  Every chunk keeps the heading
path, which later powers citation display and section-level evaluation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import split_sentences
from .types import Chunk, Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


@dataclass(slots=True)
class _Section:
    heading_path: list[str]
    body_lines: list[str]


def _parse_sections(text: str) -> list[_Section]:
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current = _Section(heading_path=[], body_lines=[])

    for raw_line in text.splitlines():
        match = _HEADING_RE.match(raw_line)
        if match is None:
            current.body_lines.append(raw_line)
            continue
        level = len(match.group(1))
        heading = match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        # Flush the previous section before starting the new one.
        if any(line.strip() for line in current.body_lines):
            sections.append(current)
        current = _Section(heading_path=[h for _, h in stack], body_lines=[])
    if any(line.strip() for line in current.body_lines):
        sections.append(current)
    return sections


def _hard_split(text: str, max_chars: int, overlap: int) -> list[str]:
    """Fallback splitter for text without sentence punctuation."""
    step = max(1, max_chars - overlap)
    return [text[i : i + max_chars] for i in range(0, len(text), step)]


def _window_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split one section body into sentence-aligned overlapping windows."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    units = split_sentences(text)
    if not units:
        return _hard_split(text, max_chars, overlap)
    windows: list[str] = []
    current: list[str] = []
    current_len = 0
    last_units: list[str] = []

    for unit in units:
        if len(unit) > max_chars:
            if current:
                windows.append("".join(current).strip())
                last_units = current[:]
                current, current_len = [], 0
            for piece in _hard_split(unit, max_chars, overlap):
                windows.append(piece)
                last_units = [piece]
            continue
        if current_len + len(unit) > max_chars and current:
            windows.append("".join(current).strip())
            last_units = current[:]
            # Carry the tail sentences of the previous window as overlap.
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(last_units):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev)
            current, current_len = tail, tail_len
        current.append(unit)
        current_len += len(unit)
    if current:
        windows.append("".join(current).strip())
    return windows


def chunk_document(
    document: Document,
    *,
    max_chars: int = 420,
    overlap: int = 60,
    min_chars: int = 20,
) -> list[Chunk]:
    """Chunk one Markdown document by headings and length budget."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be in [0, max_chars)")

    sections = _parse_sections(document.text)
    chunks: list[Chunk] = []
    ordinal = 0
    for section in sections:
        body = "\n".join(section.body_lines).strip()
        if not body:
            continue
        heading_path = " > ".join(section.heading_path)
        # The H1 is the document title; keep deeper headings as the path.
        if section.heading_path and section.heading_path[0] == document.title:
            deeper = section.heading_path[1:]
            heading_path = " > ".join(deeper)
        # Merge tiny sections with the preceding chunk of the same path.
        if (
            len(body) < min_chars
            and chunks
            and chunks[-1].doc_id == document.doc_id
            and chunks[-1].heading_path == heading_path
        ):
            previous = chunks[-1]
            merged = (previous.text + "\n" + body).strip()
            if len(merged) <= max_chars:
                chunks[-1] = Chunk(
                    chunk_id=previous.chunk_id,
                    doc_id=previous.doc_id,
                    title=previous.title,
                    heading_path=previous.heading_path or heading_path,
                    text=merged,
                    ordinal=previous.ordinal,
                    source=previous.source,
                    metadata=dict(previous.metadata),
                )
                continue
        for window in _window_text(body, max_chars, overlap):
            chunk = Chunk(
                chunk_id=f"{document.doc_id}#{ordinal:03d}",
                doc_id=document.doc_id,
                title=document.title,
                heading_path=heading_path,
                text=window,
                ordinal=ordinal,
                source=document.source,
                metadata=dict(document.metadata),
            )
            chunks.append(chunk)
            ordinal += 1
    return chunks


def chunk_documents(
    documents: list[Document], **kwargs: int
) -> list[Chunk]:
    """Chunk a list of documents; ``kwargs`` are forwarded to chunk_document."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, **kwargs))
    return chunks
