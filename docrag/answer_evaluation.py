"""Answer-level evaluation: key points, citation correctness, refusal and faithfulness.

All metrics are deterministic and dependency-free so the extractive baseline can be
evaluated without an API key. ``llm`` mode uses the configured OpenAI-compatible
client and is scored with the same heuristics; no LLM-as-judge is required.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .pipeline import RagPipeline
from .text import normalize_text, split_sentences, tokenize
from .types import Answer, Citation

_REFUSAL_PHRASES = ("无法从当前资料确认", "无法从当前资料", "没有检索到相关资料", "无法回答该问题")
_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass(slots=True)
class AnswerEvalSample:
    query: str
    expected_points: list[list[str]]
    should_refuse: bool = False
    evidence: list[dict[str, str]] | None = None
    sample_id: str = ""

    def __post_init__(self) -> None:
        if self.evidence is None:
            self.evidence = []


def _parse_points(raw: Any, line_no: int) -> list[list[str]]:
    if not isinstance(raw, list):
        raise ValueError(f"answer eval line {line_no} needs a list for 'expected_points'")
    points: list[list[str]] = []
    for item in raw:
        aliases = [part.strip() for part in str(item).split("|") if part.strip()]
        if not aliases:
            raise ValueError(f"answer eval line {line_no} has an empty expected point")
        points.append(aliases)
    return points


def load_answer_eval_set(path: str | Path) -> list[AnswerEvalSample]:
    """Load JSONL rows with ``query``, ``expected_points``, ``should_refuse`` and ``evidence``."""
    samples: list[AnswerEvalSample] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("query"):
                raise ValueError(f"answer eval line {line_no} needs 'query'")
            refusal = bool(row.get("should_refuse", False))
            points = _parse_points(row.get("expected_points", []), line_no)
            evidence = list(row.get("evidence", []))
            if not refusal and not points:
                raise ValueError(f"answer eval line {line_no} needs expected_points")
            if not refusal and not evidence:
                raise ValueError(f"answer eval line {line_no} needs evidence")
            samples.append(
                AnswerEvalSample(
                    query=row["query"],
                    expected_points=points,
                    should_refuse=refusal,
                    evidence=evidence,
                    sample_id=str(row.get("id", line_no)),
                )
            )
    return samples


def extract_citation_indices(text: str) -> list[int]:
    """Return unique citation indices in order of first appearance."""
    seen: set[int] = set()
    indices: list[int] = []
    for match in _CITATION_RE.finditer(text or ""):
        index = int(match.group(1))
        if index not in seen:
            seen.add(index)
            indices.append(index)
    return indices


def citation_is_correct(citation: Citation, sample: AnswerEvalSample) -> bool:
    for label in sample.evidence or []:
        if citation.doc_id != label.get("doc_id"):
            continue
        section = label.get("section", "")
        if not section or section in citation.heading_path:
            return True
    return False


def is_refusal(answer: Answer) -> bool:
    if answer.mode == "no-answer":
        return True
    text = answer.answer or ""
    return not text.strip() or any(phrase in text for phrase in _REFUSAL_PHRASES)


def _point_hit(answer_text: str, aliases: list[str]) -> bool:
    normalized = normalize_text(answer_text)
    return any(normalize_text(alias) in normalized for alias in aliases)


def _strip_citations(text: str) -> str:
    text = _CITATION_RE.sub("", text or "")
    text = text.replace("根据资料：", "").replace("根据资料:", "")
    return text.strip()


def _claim_supported(
    claim: str,
    citations: list[Citation],
    cited_by_claim: list[int] | None = None,
    *,
    threshold: float = 0.6,
) -> bool:
    claim_tokens = set(tokenize(claim))
    if not claim_tokens:
        return True
    if cited_by_claim:
        sources = [c for c in citations if c.index in cited_by_claim]
    else:
        sources = citations
    if not sources:
        return False
    source_tokens: set[str] = set()
    for citation in sources:
        source_tokens.update(tokenize(citation.text))
    overlap = len(claim_tokens & source_tokens) / len(claim_tokens)
    return overlap >= threshold


def answer_metrics(answers: list[Answer], samples: list[AnswerEvalSample]) -> dict[str, Any]:
    """Score answers against answer-level labels with transparent lexical heuristics."""
    total = max(1, len(samples))
    tp = tn = fp = fn = 0
    point_hits = 0
    point_total = 0
    citations_total = 0
    citations_correct = 0
    claims_total = 0
    claims_supported = 0

    for answer, sample in zip(answers, samples):
        refused = is_refusal(answer)
        if sample.should_refuse and refused:
            tp += 1
        elif sample.should_refuse and not refused:
            fn += 1
        elif not sample.should_refuse and refused:
            fp += 1
        else:
            tn += 1

        text = answer.answer or ""
        indices = extract_citation_indices(text)
        by_index = {c.index: c for c in answer.citations}
        for index in indices:
            citations_total += 1
            citation = by_index.get(index)
            if citation is not None and citation_is_correct(citation, sample):
                citations_correct += 1

        if not sample.should_refuse and not refused:
            for aliases in sample.expected_points:
                point_total += 1
                if _point_hit(text, aliases):
                    point_hits += 1

        if not refused:
            for sentence in split_sentences(_strip_citations(text)):
                claim = _strip_citations(sentence)
                if not set(tokenize(claim)):
                    continue
                claims_total += 1
                sentence_indices = extract_citation_indices(sentence)
                if _claim_supported(claim, answer.citations, sentence_indices or None):
                    claims_supported += 1

    refusal_accuracy = (tp + tn) / total
    refusal_precision = tp / (tp + fp) if (tp + fp) else 0.0
    refusal_recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "key_point_recall": round(point_hits / point_total, 4) if point_total else 0.0,
        "key_points_hit": point_hits,
        "key_points_total": point_total,
        "citation_accuracy": round(citations_correct / citations_total, 4) if citations_total else 0.0,
        "citations_correct": citations_correct,
        "citations_total": citations_total,
        "refusal_accuracy": round(refusal_accuracy, 4),
        "refusal_precision": round(refusal_precision, 4),
        "refusal_recall": round(refusal_recall, 4),
        "refusal_confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "faithfulness": round(claims_supported / claims_total, 4) if claims_total else 0.0,
        "faithful_claims": claims_supported,
        "claims_total": claims_total,
    }


def evaluate_answers(
    pipeline: RagPipeline,
    samples: list[AnswerEvalSample],
    *,
    modes: Iterable[str] = ("extractive",),
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run extractive and/or LLM answer modes and aggregate metrics plus per-query rows."""
    report: dict[str, Any] = {"queries": len(samples), "results": {}}
    if meta:
        report["config"] = meta
    for mode in modes:
        if mode not in {"extractive", "llm"}:
            raise ValueError(f"unknown answer mode: {mode}")
        if mode == "llm" and pipeline.llm is None:
            raise ValueError("llm mode requires DOCRAG_LLM_BASE_URL and DOCRAG_LLM_MODEL")
        answers: list[Answer] = []
        latencies: list[float] = []
        for sample in samples:
            started = time.perf_counter()
            answer = pipeline.answer(sample.query, use_llm=(mode == "llm"))
            latencies.append((time.perf_counter() - started) * 1000)
            answers.append(answer)
        metrics = answer_metrics(answers, samples)
        metrics["avg_latency_ms"] = round(sum(latencies) / max(1, len(latencies)), 3)
        rows = []
        for answer, sample in zip(answers, samples):
            text = answer.answer or ""
            rows.append(
                {
                    "id": sample.sample_id,
                    "query": sample.query,
                    "should_refuse": sample.should_refuse,
                    "predicted_refusal": is_refusal(answer),
                    "mode": answer.mode,
                    "answer": text,
                    "citations": [
                        {"index": c.index, "chunk_id": c.chunk_id, "doc_id": c.doc_id, "heading_path": c.heading_path}
                        for c in answer.citations
                    ],
                    "key_points": [
                        {"point": aliases[0], "hit": _point_hit(text, aliases)}
                        for aliases in sample.expected_points
                    ],
                }
            )
        metrics["per_query"] = rows
        report["results"][mode] = metrics
    return report
