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


def _union_bbox(bboxes: list[list[float]]) -> list[float] | None:
    if not bboxes:
        return None
    return [
        round(min(b[0] for b in bboxes), 2),
        round(min(b[1] for b in bboxes), 2),
        round(max(b[2] for b in bboxes), 2),
        round(max(b[3] for b in bboxes), 2),
    ]


def _chunk_layout(
    document: Document,
    blocks: list[dict],
    *,
    max_chars: int,
    overlap: int,
) -> list[Chunk]:
    """Chunk PDF layout blocks.

    Text blocks (paragraphs / lists) are windowed within a heading section,
    while every table and captioned figure becomes its own retrieval unit with
    ``page``, ``bbox``, ``block_type`` and ``caption`` metadata.  Paragraph
    chunks in the same section carry ``related_captions`` so a body passage
    stays associated with the figures/tables around it.
    """
    base_metadata = {
        key: value for key, value in document.metadata.items() if key != "layout_blocks"
    }
    sections: list[tuple[list[tuple[int, str]], list[dict]]] = []
    stack: list[tuple[int, str]] = []
    current: list[dict] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "heading":
            if current:
                sections.append((list(stack), current))
                current = []
            level = int(block.get("level") or 1)
            while stack and stack[-1][0] >= level:
                stack.pop()
            heading_title = str(block.get("text") or "").strip()
            if heading_title:
                stack.append((level, heading_title))
        elif block.get("text") or block.get("table_markdown"):
            current.append(block)
    if current:
        sections.append((list(stack), current))

    chunks: list[Chunk] = []
    ordinal = 0

    def emit(
        text: str,
        *,
        page: int | None,
        bbox: list[float] | None,
        block_type: str,
        heading_path: str,
        extra: dict | None = None,
    ) -> None:
        nonlocal ordinal
        text = (text or "").strip()
        if not text:
            return
        metadata = dict(base_metadata)
        metadata.update(
            {"page": page, "bbox": bbox, "block_type": block_type, "caption": None}
        )
        if extra:
            metadata.update(extra)
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}#{ordinal:03d}",
                doc_id=document.doc_id,
                title=document.title,
                heading_path=heading_path,
                text=text,
                ordinal=ordinal,
                source=document.source,
                metadata=metadata,
            )
        )
        ordinal += 1

    for stack_snapshot, section_blocks in sections:
        path = [title for _, title in stack_snapshot]
        if path and path[0] == document.title:
            path = path[1:]
        heading_path = " > ".join(path)
        related_captions = [
            str(block["caption"])
            for block in section_blocks
            if block.get("type") in {"table", "figure"} and block.get("caption")
        ]
        buffer: list[dict] = []
        buffer_len = 0
        buffer_type: str | None = None

        def flush_buffer() -> None:
            nonlocal buffer, buffer_len, buffer_type
            if not buffer:
                return
            first_page = buffer[0].get("page")
            same_page_boxes = [
                block["bbox"]
                for block in buffer
                if block.get("page") == first_page and block.get("bbox")
            ]
            pages = sorted(
                {block.get("page") for block in buffer if block.get("page") is not None}
            )
            emit(
                "\n".join(str(block.get("text") or "").strip() for block in buffer),
                page=first_page,
                bbox=_union_bbox(same_page_boxes),
                block_type=buffer_type or "paragraph",
                heading_path=heading_path,
                extra={
                    "pages": pages,
                    "block_ids": [
                        block["block_id"] for block in buffer if block.get("block_id")
                    ],
                    "related_captions": list(related_captions),
                },
            )
            buffer = []
            buffer_len = 0
            buffer_type = None

        for block in section_blocks:
            block_type = block.get("type")
            page = block.get("page")
            bbox = block.get("bbox")
            block_ids = [block["block_id"]] if block.get("block_id") else []
            pages = [page] if page is not None else []
            if block_type == "table":
                flush_buffer()
                markdown = str(block.get("table_markdown") or "")
                caption = block.get("caption")
                text = (
                    f"{caption}\n{markdown}"
                    if caption and markdown
                    else (markdown or str(block.get("text") or ""))
                )
                emit(
                    text,
                    page=page,
                    bbox=bbox,
                    block_type="table",
                    heading_path=heading_path,
                    extra={
                        "caption": caption,
                        "caption_bbox": block.get("caption_bbox"),
                        "table_markdown": markdown,
                        "table_rows": block.get("table_rows") or [],
                        "pages": pages,
                        "block_ids": block_ids,
                    },
                )
                continue
            if block_type == "figure":
                flush_buffer()
                caption = block.get("caption")
                text = str(caption or block.get("text") or "").strip()
                if not text:
                    continue  # uncaptioned figures are not retrievable
                emit(
                    text,
                    page=page,
                    bbox=bbox,
                    block_type="figure",
                    heading_path=heading_path,
                    extra={
                        "caption": caption,
                        "caption_bbox": block.get("caption_bbox"),
                        "image_path": block.get("image_path"),
                        "caption_only": bool(block.get("caption_only")),
                        "pages": pages,
                        "block_ids": block_ids,
                    },
                )
                continue
            text = str(block.get("text") or "").strip()
            if not text:
                continue
            if len(text) > max_chars:
                flush_buffer()
                for window in _window_text(text, max_chars, overlap):
                    emit(
                        window,
                        page=page,
                        bbox=bbox,
                        block_type=str(block_type or "paragraph"),
                        heading_path=heading_path,
                        extra={
                            "pages": pages,
                            "block_ids": block_ids,
                            "related_captions": list(related_captions),
                        },
                    )
                continue
            this_type = str(block_type or "paragraph")
            # Each paragraph is its own unit (precise bbox); consecutive list
            # items are grouped until the character budget is reached.
            if buffer and (
                buffer_type != this_type
                or this_type == "paragraph"
                or buffer_len + len(text) + 1 > max_chars
            ):
                flush_buffer()
            if not buffer:
                buffer_type = this_type
            buffer.append(block)
            buffer_len += len(text) + 1
        flush_buffer()
    return chunks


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

    layout_blocks = (document.metadata or {}).get("layout_blocks")
    if layout_blocks:
        return _chunk_layout(
            document, list(layout_blocks), max_chars=max_chars, overlap=overlap
        )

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
