"""PDF unit retrieval evaluation: page / block-type / caption aware metrics.

Labels in ``data/pdf_eval_set.jsonl`` are more specific than plain qrels::

    {"query": "管理费率是多少",
     "relevant": [{"doc_id": "fund_report", "page": 1,
                   "block_type": "table", "caption_contains": "表 1"}]}

A hit is relevant only when it satisfies every constraint in a label (doc id,
optional page, block_type, section substring, caption substring, text
substring).  Besides Recall@K / MRR this module reports whether the top-1 hit
lands on the labelled page and whether its block type matches the requested
unit type (independently of each other, so a body paragraph on the right page
does not count as the right unit type), the fraction of relevant units found
(label-level recall), and how many returned hits carry page + bbox provenance.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .pipeline import RagPipeline
from .types import SearchHit


@dataclass(slots=True)
class PdfEvalSample:
    query: str
    relevant: list[dict[str, Any]]


def load_pdf_eval_set(path: str | Path) -> list[PdfEvalSample]:
    """Load JSONL rows: ``{"query": ..., "relevant": [{"doc_id": ..., ...}]}``."""
    samples: list[PdfEvalSample] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("query") or not row.get("relevant"):
                raise ValueError(f"pdf eval line {line_no} needs 'query' and non-empty 'relevant'")
            relevant = list(row["relevant"])
            for label in relevant:
                if not isinstance(label, dict) or not label.get("doc_id"):
                    raise ValueError(f"pdf eval line {line_no}: each relevant label needs 'doc_id'")
            samples.append(PdfEvalSample(query=str(row["query"]), relevant=relevant))
    return samples


def label_matches(hit: SearchHit, label: dict[str, Any]) -> bool:
    """Return True when ``hit`` satisfies every constraint in ``label``."""
    if hit.doc_id != label.get("doc_id"):
        return False
    metadata = hit.metadata or {}
    if "page" in label and metadata.get("page") != label["page"]:
        return False
    if "block_type" in label and metadata.get("block_type") != label["block_type"]:
        return False
    if label.get("section") and label["section"] not in (hit.heading_path or ""):
        return False
    if label.get("caption_contains") and label["caption_contains"] not in (
        metadata.get("caption") or ""
    ):
        return False
    if label.get("text_contains") and label["text_contains"] not in (hit.text or ""):
        return False
    return True


def _has_location(hit: SearchHit) -> bool:
    metadata = hit.metadata or {}
    bbox = metadata.get("bbox")
    return (
        isinstance(metadata.get("page"), int)
        and isinstance(bbox, (list, tuple))
        and len(bbox) == 4
    )


def _metrics(
    hits_by_query: list[list[SearchHit]],
    samples: list[PdfEvalSample],
    ks: tuple[int, ...],
) -> dict[str, float]:
    total = max(1, len(samples))
    hits_at = {k: 0 for k in ks}
    label_recall = {k: 0.0 for k in ks}
    reciprocal_rank = 0.0
    page_correct_at_1 = 0
    page_queries = 0
    type_correct_at_1 = 0
    type_queries = 0
    located_at = {k: 0 for k in ks}
    returned_at = {k: 0 for k in ks}
    for hits, sample in zip(hits_by_query, samples):
        first_rank = 0
        for rank, hit in enumerate(hits, start=1):
            if any(label_matches(hit, label) for label in sample.relevant):
                first_rank = rank
                break
        for k in ks:
            top = hits[:k]
            if first_rank and first_rank <= k:
                hits_at[k] += 1
            matched = sum(
                1
                for label in sample.relevant
                if any(label_matches(hit, label) for hit in top)
            )
            label_recall[k] += matched / len(sample.relevant)
        if first_rank:
            reciprocal_rank += 1.0 / first_rank
        top1 = hits[0] if hits else None
        top1_meta = (top1.metadata or {}) if top1 is not None else {}
        page_labels = [
            label
            for label in sample.relevant
            if "page" in label and top1 is not None and top1.doc_id == label.get("doc_id")
        ]
        if page_labels:
            page_queries += 1
            if any(top1_meta.get("page") == label["page"] for label in page_labels):
                page_correct_at_1 += 1
        type_labels = [
            label
            for label in sample.relevant
            if "block_type" in label and top1 is not None and top1.doc_id == label.get("doc_id")
        ]
        if type_labels:
            type_queries += 1
            if any(top1_meta.get("block_type") == label["block_type"] for label in type_labels):
                type_correct_at_1 += 1
        for k in ks:
            for hit in hits[:k]:
                returned_at[k] += 1
                if _has_location(hit):
                    located_at[k] += 1
    result: dict[str, float] = {
        f"recall@{k}": round(hits_at[k] / total, 4) for k in ks
    }
    result.update(
        {f"label_recall@{k}": round(label_recall[k] / total, 4) for k in ks}
    )
    result["mrr"] = round(reciprocal_rank / total, 4)
    result["page_accuracy@1"] = round(page_correct_at_1 / max(1, page_queries), 4)
    result["block_type_accuracy@1"] = round(
        type_correct_at_1 / max(1, type_queries), 4
    )
    for k in ks:
        result[f"bbox_coverage@{k}"] = round(located_at[k] / max(1, returned_at[k]), 4)
    return result


def evaluate_pdf_retrieval(
    pipeline: RagPipeline,
    samples: list[PdfEvalSample],
    *,
    ks: tuple[int, ...] = (1, 3, 5),
    modes: tuple[tuple[str, bool], ...] = (
        ("bm25", False),
        ("vector", False),
        ("hybrid", False),
        ("hybrid", True),
    ),
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate retriever variants on page/unit-aware PDF qrels."""
    max_k = max(ks)
    report: dict[str, Any] = {"queries": len(samples), "results": {}}
    if meta:
        report["config"] = meta
    for mode, rerank in modes:
        hits_by_query: list[list[SearchHit]] = []
        latencies: list[float] = []
        for sample in samples:
            started = time.perf_counter()
            hits = pipeline.search(sample.query, top_k=max_k, mode=mode, rerank=rerank)
            latencies.append((time.perf_counter() - started) * 1000)
            hits_by_query.append(hits)
        key = f"{mode}{'+rerank' if rerank else ''}"
        metrics = _metrics(hits_by_query, samples, ks)
        metrics["avg_latency_ms"] = round(
            sum(latencies) / max(1, len(latencies)), 3
        )
        report["results"][key] = metrics
    return report
