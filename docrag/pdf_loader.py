"""Optional PDF layout parsing built on PyMuPDF (``fitz``).

PyMuPDF is an optional dependency (``pip install -e ".[pdf]"``) and is imported
lazily only when a PDF is actually loaded, so the default Markdown/TXT/JSONL
paths and the test-suite keep working without it.

The loader turns every page into an ordered list of layout blocks
(``heading`` / ``paragraph`` / ``list`` / ``table`` / ``figure``) that carry a
1-based page number and a PDF-point bounding box ``[x0, y0, x1, y1]``.  Tables
are extracted into Markdown and JSON rows, figures/tables get their nearest
caption, and the blocks are stored on the returned :class:`Document` under
``metadata["layout_blocks"]`` where :func:`docrag.chunking.chunk_document`
turns them into independent, citable retrieval units.

Scope / limitations: this is an offline heuristic baseline, not a layout
model.  Reading order is top-to-bottom then left-to-right by block bbox (no
multi-column reconstruction), headings come from the PDF outline or font-size
heuristics, and tables rely on ruled grids that PyMuPDF's ``find_tables`` can
detect.  There is **no OCR**: scanned/image-only pages must be OCR'd in a
pre-step (e.g. ``ocrmypdf``) before loading.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .types import Document

PDF_INSTALL_HINT = 'pip install -e ".[pdf]"'


class PDFDependencyError(ImportError):
    """Raised when a PDF is loaded without the optional PyMuPDF extra installed."""


def _require_fitz() -> Any:
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]  # PyMuPDF >= 1.24
    except ImportError:  # pragma: no cover - older PyMuPDF releases only ship ``fitz``
        try:
            import fitz  # type: ignore[import-not-found,no-redef]
        except ImportError as exc:
            raise PDFDependencyError(
                "PDF layout parsing requires the optional dependency PyMuPDF, which is not installed. "
                f"Install it with: {PDF_INSTALL_HINT}"
            ) from exc
    return fitz


_TABLE_CAPTION_RE = re.compile(r"^\s*(?:表|Table)\s*[0-9０-９A-Za-z一二三四五六七八九十]+", re.IGNORECASE)
_FIGURE_CAPTION_RE = re.compile(
    r"^\s*(?:图|Figure|Fig\.?|Chart)\s*[0-9０-９A-Za-z一二三四五六七八九十]+", re.IGNORECASE
)
_BULLET_RE = re.compile(r"^\s*(?:[•·▪◦●○■□➢➤\-–—*]|\d+[.)、]|[（(]\d+[)）])\s*")
_CJK_RE = re.compile(r"[\u3000-\u9fff\uff00-\uffef]")
_SENTENCE_END = "。.；;，,、"


_CAPTION_FORBIDDEN_CHARS = "。；，,、；;！？!?"


def _caption_kind(text: str, *, n_lines: int) -> str | None:
    """Return ``"table"`` / ``"figure"`` for a short standalone caption block.

    A caption is a single short line that starts with ``表 N`` / ``图 N`` (or the
    English equivalents) and reads like a title: it carries no sentence
    punctuation.  That keeps body references such as "图 1 显示，……" or
    "表 2 中，……" from being mistaken for captions.
    """
    stripped = text.strip()
    if not stripped or n_lines > 1 or len(stripped) > 80:
        return None
    if stripped[-1] in _SENTENCE_END:
        return None
    if any(char in stripped for char in _CAPTION_FORBIDDEN_CHARS):
        return None
    if _TABLE_CAPTION_RE.match(stripped):
        return "table"
    if _FIGURE_CAPTION_RE.match(stripped):
        return "figure"
    return None


def _list_like(lines: list[str]) -> bool:
    return bool(lines) and all(_BULLET_RE.match(line) for line in lines if line.strip())


def _text_from_lines(lines: list[str]) -> str:
    if _list_like(lines):
        return "\n".join(line.strip() for line in lines if line.strip())
    return _join_lines(lines)


def _is_continuation(prev: dict[str, Any], cur: dict[str, Any]) -> bool:
    """True when ``cur`` is a wrapped-line continuation of ``prev``.

    PyMuPDF sometimes splits a wrapped paragraph (or a bullet list) into
    several text blocks.  Continuation lines sit right below the previous
    block, share its left edge and font size, and are separated by far less
    than a line height.
    """
    if prev.get("kind") != "text" or cur.get("kind") != "text":
        return False
    prev_h = prev["bbox"][3] - prev["bbox"][1]
    cur_h = cur["bbox"][3] - cur["bbox"][1]
    height = min(prev_h, cur_h)
    if height <= 0:
        return False
    gap = cur["bbox"][1] - prev["bbox"][3]
    if gap < -1.0 or gap > height * 0.5:
        return False
    if abs(cur["bbox"][0] - prev["bbox"][0]) > 2.0:
        return False
    return abs(cur["size"] - prev["size"]) <= 0.6


def _append_text_block(raw_blocks: list[dict[str, Any]], entry: dict[str, Any]) -> None:
    if raw_blocks and _is_continuation(raw_blocks[-1], entry):
        prev = raw_blocks[-1]
        prev["lines"] = [*prev["lines"], *entry["lines"]]
        prev["n_lines"] = len(prev["lines"])
        prev["bbox"] = _union_bbox([prev["bbox"], entry["bbox"]]) or prev["bbox"]
        prev["text"] = _text_from_lines(prev["lines"])
        prev["size"] = max(prev["size"], entry["size"])
        prev["all_bold"] = bool(prev["all_bold"] and entry["all_bold"])
        return
    raw_blocks.append(entry)


def _join_lines(lines: list[str]) -> str:
    """Join PDF text lines into one paragraph, without spaces between CJK chars."""
    out = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not out:
            out = line
        elif _CJK_RE.match(out[-1]) or _CJK_RE.match(line[0]):
            out += line
        else:
            out += " " + line
    return out


def rows_to_markdown(rows: list[list[str]]) -> str:
    """Render table rows as a GitHub-flavoured Markdown table."""
    rows = [list(row) for row in rows if any(str(cell).strip() for cell in row)]
    if not rows:
        return ""

    def esc(cell: Any) -> str:
        return " ".join(str(cell).split()).replace("|", "\\|")

    width = max(len(row) for row in rows)
    norm = [row + [""] * (width - len(row)) for row in rows]
    header = "| " + " | ".join(esc(c) for c in norm[0]) + " |"
    divider = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(esc(c) for c in row) + " |" for row in norm[1:]]
    return "\n".join([header, divider, *body])


def _bbox_list(bbox: Any) -> list[float]:
    return [round(float(v), 2) for v in bbox]


def _union_bbox(bboxes: list[list[float]]) -> list[float] | None:
    if not bboxes:
        return None
    return [
        round(min(b[0] for b in bboxes), 2),
        round(min(b[1] for b in bboxes), 2),
        round(max(b[2] for b in bboxes), 2),
        round(max(b[3] for b in bboxes), 2),
    ]


def _intersects_table(bbox: Any, table_bboxes: list[Any], threshold: float = 0.5) -> bool:
    ax0, ay0, ax1, ay1 = (float(v) for v in bbox)
    area = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    for tb in table_bboxes:
        ix0, iy0 = max(ax0, float(tb[0])), max(ay0, float(tb[1]))
        ix1, iy1 = min(ax1, float(tb[2])), min(ay1, float(tb[3]))
        if ix1 > ix0 and iy1 > iy0 and (ix1 - ix0) * (iy1 - iy0) / area > threshold:
            return True
    return False


def _pick_caption(
    target_bbox: list[float], kind: str, candidates: list[dict[str, Any]]
) -> int | None:
    """Pick the nearest caption of ``kind`` for a table/figure bbox."""
    tx0, ty0, tx1, ty1 = target_bbox
    best: tuple[tuple[float, float], int] | None = None
    for index, cand in enumerate(candidates):
        if cand["kind"] != kind:
            continue
        cx0, cy0, cx1, cy1 = cand["bbox"]
        overlap = min(tx1, cx1) - max(tx0, cx0)
        if overlap < 0.3 * max(1e-6, min(tx1 - tx0, cx1 - cx0)):
            continue
        gap: float | None = None
        if kind == "figure":  # captions usually below a figure
            below = cy0 - ty1
            above = ty0 - cy1
            if -2 <= below <= 70:
                gap = max(below, 0.0)
            elif -2 <= above <= 40:
                gap = max(above, 0.0) + 25.0
        else:  # captions usually above a table
            above = ty0 - cy1
            below = cy0 - ty1
            if -2 <= above <= 70:
                gap = max(above, 0.0)
            elif -2 <= below <= 40:
                gap = max(below, 0.0) + 25.0
        if gap is None:
            continue
        key = (gap, abs((cx0 + cx1) / 2 - (tx0 + tx1) / 2))
        if best is None or key < best[0]:
            best = (key, index)
    return None if best is None else best[1]


def load_pdf(
    path: str | Path,
    *,
    doc_id: str | None = None,
    title: str | None = None,
    extract_figures_dir: str | Path | None = None,
    extract_dpi: int = 110,
    min_figure_size: float = 24.0,
) -> Document:
    """Parse one PDF into a :class:`Document` with page/bbox layout blocks.

    ``extract_figures_dir`` optionally renders each captioned figure region to
    a PNG and stores its path in ``metadata["image_path"]``.  Passing ``None``
    (the default) keeps everything in memory.
    """
    fitz = _require_fitz()
    path = Path(path)
    doc = fitz.open(str(path))
    try:
        if getattr(doc, "needs_pass", False):
            raise ValueError(f"PDF is encrypted and cannot be read: {path}")
        page_count = len(doc)
        toc_entries: list[tuple[int, str, int]] = [
            (int(level), str(text).strip(), int(page))
            for level, text, page in (doc.get_toc(simple=True) or [])
            if 1 <= int(page) <= page_count
        ]
        toc_by_page: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for level, toc_title, page_no in toc_entries:
            toc_by_page[page_no].append((level, toc_title))

        size_weights: Counter[float] = Counter()
        raw_pages: list[dict[str, Any]] = []
        empty_pages: list[int] = []
        figure_counter = 0
        out_dir = Path(extract_figures_dir) if extract_figures_dir else None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
        stem = doc_id or path.stem

        for page_index in range(page_count):
            page = doc.load_page(page_index)
            page_no = page_index + 1
            dict_data = page.get_text("dict")
            raw_blocks: list[dict[str, Any]] = []

            tables: list[dict[str, Any]] = []
            table_bboxes: list[Any] = []
            try:
                finder = page.find_tables()
                found = list(getattr(finder, "tables", []) or [])
            except Exception:  # pragma: no cover - depends on PyMuPDF version / page content
                found = []
            for tab in found:
                rows = [
                    [" ".join(str(cell).split()) if cell is not None else "" for cell in row]
                    for row in (tab.extract() or [])
                ]
                rows = [row for row in rows if any(cell for cell in row)]
                if not rows:
                    continue
                table_bboxes.append(tab.bbox)
                tables.append({"bbox": _bbox_list(tab.bbox), "rows": rows})

            text_block_count = 0
            images: list[dict[str, Any]] = []
            for block in dict_data.get("blocks", []):
                bbox = _bbox_list(block.get("bbox", (0, 0, 0, 0)))
                if block.get("type") == 1:  # image block
                    width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
                    if width < min_figure_size or height < min_figure_size:
                        continue
                    if _intersects_table(bbox, table_bboxes):
                        continue
                    images.append({"bbox": bbox})
                    continue
                if block.get("type") != 0:
                    continue
                if _intersects_table(bbox, table_bboxes):
                    continue
                lines: list[str] = []
                sizes: list[tuple[float, int]] = []
                bold_chars = 0
                total_chars = 0
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = "".join(str(span.get("text", "")) for span in spans).strip()
                    if not line_text:
                        continue
                    lines.append(line_text)
                    for span in spans:
                        text_len = len(str(span.get("text", "")).strip())
                        if not text_len:
                            continue
                        size = round(float(span.get("size", 10.0)) * 2) / 2
                        sizes.append((size, text_len))
                        total_chars += text_len
                        try:
                            if int(span.get("flags", 0)) & 16:
                                bold_chars += text_len
                        except (TypeError, ValueError):
                            pass
                if not lines:
                    continue
                text_block_count += 1
                max_size = max((size for size, _ in sizes), default=10.0)
                for size, text_len in sizes:
                    size_weights[size] += text_len
                _append_text_block(
                    raw_blocks,
                    {
                        "kind": "text",
                        "bbox": bbox,
                        "lines": lines,
                        "text": _text_from_lines(lines),
                        "n_lines": len(lines),
                        "size": max_size,
                        "all_bold": bool(total_chars) and bold_chars == total_chars,
                    },
                )
            if text_block_count == 0:
                empty_pages.append(page_no)
            raw_pages.append(
                {"page": page_no, "blocks": raw_blocks, "tables": tables, "images": images}
            )

        if not size_weights:
            body_size = 10.0
        else:
            body_size = size_weights.most_common(1)[0][0]

        # First pass: classify text blocks and pick captions, collect heading sizes.
        heading_sizes: set[float] = set()
        classified_pages: list[dict[str, Any]] = []
        for per_page in raw_pages:
            page_no = per_page["page"]
            toc_entries_page = toc_by_page.get(page_no, [])
            caption_candidates: list[dict[str, Any]] = []
            consumed: set[int] = set()
            classified: list[dict[str, Any]] = []
            for idx, block in enumerate(per_page["blocks"]):
                text = block["text"]
                cap_kind = _caption_kind(text, n_lines=block["n_lines"])
                if cap_kind is not None:
                    caption_candidates.append(
                        {"index": idx, "kind": cap_kind, "bbox": block["bbox"], "text": text}
                    )
                    continue
                size = block["size"]
                toc_level = None
                norm_text = re.sub(r"\s+", "", text)
                for level, toc_title in toc_entries_page:
                    norm_title = re.sub(r"\s+", "", toc_title)
                    if norm_title and (norm_text == norm_title or norm_text.startswith(norm_title)):
                        toc_level = level
                        break
                is_big = size >= body_size * 1.12 and size >= body_size + 1.0
                is_heading = (is_big or toc_level is not None) and len(text) <= 120 and block["n_lines"] <= 3
                if is_heading:
                    heading_sizes.add(size)
                    classified.append(
                        {
                            "type": "heading",
                            "text": text,
                            "bbox": block["bbox"],
                            "size": size,
                            "toc_level": toc_level,
                            "n_lines": block["n_lines"],
                        }
                    )
                    continue
                if all(_BULLET_RE.match(line) for line in block["lines"] if line.strip()):
                    btype = "list"
                else:
                    btype = "paragraph"
                classified.append({"type": btype, "text": text, "bbox": block["bbox"]})

            for item in classified:
                item.setdefault("level", None)

            items: list[dict[str, Any]] = list(classified)
            tables = per_page["tables"]
            images = per_page["images"]
            for table in tables:
                cap_idx = _pick_caption(table["bbox"], "table", caption_candidates)
                caption = None
                caption_bbox = None
                if cap_idx is not None and cap_idx not in consumed:
                    consumed.add(cap_idx)
                    caption = caption_candidates[cap_idx]["text"]
                    caption_bbox = caption_candidates[cap_idx]["bbox"]
                items.append(
                    {
                        "type": "table",
                        "text": rows_to_markdown(table["rows"]),
                        "bbox": table["bbox"],
                        "caption": caption,
                        "caption_bbox": caption_bbox,
                        "table_markdown": rows_to_markdown(table["rows"]),
                        "table_rows": table["rows"],
                        "level": None,
                    }
                )
            for image in images:
                cap_idx = _pick_caption(image["bbox"], "figure", caption_candidates)
                if cap_idx is None or cap_idx in consumed:
                    continue  # uncaptioned figures are not indexed
                consumed.add(cap_idx)
                caption = caption_candidates[cap_idx]["text"]
                caption_bbox = caption_candidates[cap_idx]["bbox"]
                figure_counter += 1
                image_path: str | None = None
                if out_dir is not None:
                    region = _union_bbox([image["bbox"], caption_bbox])
                    pix = page.get_pixmap(clip=fitz.Rect(*region), dpi=extract_dpi)
                    target = out_dir / f"{stem}-p{page_no}-fig{figure_counter}.png"
                    pix.save(str(target))
                    image_path = str(target)
                items.append(
                    {
                        "type": "figure",
                        "text": caption,
                        "bbox": _union_bbox([image["bbox"], caption_bbox]),
                        "caption": caption,
                        "caption_bbox": caption_bbox,
                        "image_path": image_path,
                        "level": None,
                    }
                )
            # Captions left without an image: charts drawn as vector graphics
            # still carry a caption, so archive the caption as a figure unit.
            for idx, cand in enumerate(caption_candidates):
                if idx in consumed or cand["kind"] != "figure":
                    continue
                figure_counter += 1
                items.append(
                    {
                        "type": "figure",
                        "text": cand["text"],
                        "bbox": cand["bbox"],
                        "caption": cand["text"],
                        "caption_bbox": cand["bbox"],
                        "image_path": None,
                        "caption_only": True,
                        "level": None,
                    }
                )
            classified_pages.append({"page": page_no, "items": items})

        # Heading levels: prefer the PDF outline, otherwise rank font sizes.
        sorted_sizes = sorted(heading_sizes, reverse=True)
        size_level = {size: min(index + 1, 6) for index, size in enumerate(sorted_sizes)}
        for per_page in classified_pages:
            for item in per_page["items"]:
                if item["type"] == "heading":
                    if item.get("toc_level"):
                        item["level"] = int(item["toc_level"])
                    else:
                        item["level"] = size_level.get(item.get("size"), 3)

        # Second pass: order blocks top-to-bottom, left-to-right per page.
        blocks: list[dict[str, Any]] = []
        for per_page in classified_pages:
            page_no = per_page["page"]
            ordered = sorted(
                per_page["items"], key=lambda item: (round(item["bbox"][1] / 3.0), item["bbox"][0])
            )
            for index, item in enumerate(ordered):
                blocks.append(
                    {
                        "block_id": f"p{page_no}-b{index:02d}",
                        "type": item["type"],
                        "text": item["text"],
                        "page": page_no,
                        "bbox": item["bbox"],
                        "caption": item.get("caption"),
                        "caption_bbox": item.get("caption_bbox"),
                        "level": item.get("level"),
                        "table_markdown": item.get("table_markdown"),
                        "table_rows": item.get("table_rows"),
                        "image_path": item.get("image_path"),
                        "caption_only": bool(item.get("caption_only")),
                        "section": None,
                    }
                )
        # Fill the section path on every non-heading block for convenience.
        stack: list[tuple[int, str]] = []
        for block in blocks:
            if block["type"] == "heading":
                level = int(block["level"] or 1)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, block["text"]))
            else:
                block["section"] = " > ".join(t for _, t in stack)
    finally:
        doc.close()

    doc_title = title
    if not doc_title:
        for block in blocks:
            if block["type"] == "heading" and block["page"] == 1 and int(block["level"] or 1) == 1:
                doc_title = block["text"]
                break
    if not doc_title:
        for block in blocks:
            if block["type"] == "heading":
                doc_title = block["text"]
                break
    doc_title = doc_title or path.stem

    # Render a linear Markdown-like text view (used for display/inspection; the
    # chunker consumes ``layout_blocks`` directly).
    text_parts: list[str] = []
    for block in blocks:
        if block["type"] == "heading":
            text_parts.append("#" * max(1, min(int(block["level"] or 1), 6)) + " " + block["text"])
        elif block["type"] == "table":
            prefix = (block["caption"] + "\n") if block.get("caption") else ""
            text_parts.append(prefix + (block.get("table_markdown") or ""))
        elif block["type"] == "figure":
            text_parts.append(block.get("caption") or block["text"])
        else:
            text_parts.append(block["text"])
    return Document(
        doc_id=doc_id or path.stem,
        title=doc_title,
        text="\n\n".join(part for part in text_parts if part),
        source=str(path),
        metadata={
            "filename": path.name,
            "format": "pdf",
            "pages": page_count,
            "empty_pages": empty_pages,
            "layout_blocks": blocks,
        },
    )
