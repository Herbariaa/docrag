"""Command line entry point: ``python -m docrag``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluation import evaluate_pipeline, load_eval_set
from .loaders import load_corpus
from .pipeline import RagPipeline


def _build_pipeline(corpus: str, *, use_llm: bool) -> RagPipeline:
    pipeline = RagPipeline()
    documents = load_corpus(corpus)
    chunk_count = pipeline.index(documents)
    print(
        f"indexed {len(documents)} documents into {chunk_count} chunks from {corpus}",
        file=sys.stderr,
    )
    return pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docrag", description="Offline RAG toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask a question against a local corpus")
    ask.add_argument("question")
    ask.add_argument("--corpus", default="data/corpus")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    ask.add_argument("--no-rerank", action="store_true")
    ask.add_argument("--json", action="store_true")

    evaluate = sub.add_parser("eval", help="run the retrieval evaluation suite")
    evaluate.add_argument("--corpus", default="data/corpus")
    evaluate.add_argument("--eval-set", default="data/eval_set.jsonl")
    evaluate.add_argument("--output", default="")

    args = parser.parse_args(argv)
    if args.command == "ask":
        pipeline = _build_pipeline(args.corpus, use_llm=False)
        result = pipeline.answer(
            args.question,
            top_k=args.top_k,
            mode=args.mode,
            rerank=not args.no_rerank,
            use_llm=False,
        )
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(result.answer)
            print()
            for citation in result.citations:
                heading = f" · {citation.heading_path}" if citation.heading_path else ""
                print(f"[{citation.index}] {citation.title}{heading} ({citation.chunk_id})")
        return 0

    pipeline = _build_pipeline(args.corpus, use_llm=False)
    rows = load_eval_set(args.eval_set)
    report = evaluate_pipeline(pipeline, rows)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
