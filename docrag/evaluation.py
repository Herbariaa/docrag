"""Retrieval evaluation: Recall@K, MRR and latency for each retriever variant."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .pipeline import RagPipeline
from .types import SearchHit


@dataclass(slots=True)
class EvalSample:
    query: str
    relevant: list[dict[str, str]]


def load_eval_set(path: str | Path) -> list[EvalSample]:
    """Load JSONL rows: ``{"query": ..., "relevant": [{"doc_id", "section"}]}``."""
    samples: list[EvalSample] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("query") or not row.get("relevant"):
                raise ValueError(f"eval line {line_no} needs 'query' and non-empty 'relevant'")
            samples.append(EvalSample(query=row["query"], relevant=list(row["relevant"])))
    return samples


def hit_is_relevant(hit: SearchHit, sample: EvalSample) -> bool:
    for label in sample.relevant:
        if hit.doc_id != label.get("doc_id"):
            continue
        section = label.get("section", "")
        if not section or section in hit.heading_path:
            return True
    return False


def _metrics(
    hits_by_query: list[list[SearchHit]], samples: list[EvalSample], ks: tuple[int, ...]
) -> dict[str, float]:
    total = max(1, len(samples))
    recall = {k: 0 for k in ks}
    reciprocal_rank = 0.0
    for hits, sample in zip(hits_by_query, samples):
        first_rank = 0
        for rank, hit in enumerate(hits, start=1):
            if hit_is_relevant(hit, sample):
                first_rank = rank
                break
        for k in ks:
            if any(hit_is_relevant(hit, sample) for hit in hits[:k]):
                recall[k] += 1
        if first_rank:
            reciprocal_rank += 1.0 / first_rank
    result: dict[str, float] = {f"recall@{k}": round(recall[k] / total, 4) for k in ks}
    result["mrr"] = round(reciprocal_rank / total, 4)
    return result


def evaluate_pipeline(
    pipeline: RagPipeline,
    samples: list[EvalSample],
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
    """Evaluate several retriever variants on the same qrels."""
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
        metrics["avg_latency_ms"] = round(sum(latencies) / max(1, len(latencies)), 3)
        report["results"][key] = metrics
    return report
