"""Command line entry point: ``python -m docrag``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .answer_evaluation import evaluate_answers, load_answer_eval_set
from .evaluation import evaluate_pipeline, load_eval_set
from .index import LexicalReranker
from .llm import OpenAICompatibleLLM
from .loaders import load_corpus
from .pdf_evaluation import evaluate_pdf_retrieval, load_pdf_eval_set
from .pipeline import RagPipeline

_EMBEDDER_MODELS = {"hash": None, "bge-small": "BAAI/bge-small-zh-v1.5"}
_RERANKER_MODELS = {"lexical": None, "bge-base": "BAAI/bge-reranker-base"}


def _build_pipeline(
    corpus: str,
    *,
    embedder: str = "hash",
    reranker: str = "lexical",
    device: str | None = None,
    index_backend: str = "numpy",
    milvus_uri: str | None = None,
    milvus_token: str | None = None,
    milvus_collection: str = "docrag_chunks",
) -> RagPipeline:
    if embedder not in _EMBEDDER_MODELS:
        raise SystemExit(f"未知 embedder：{embedder}（可选：{', '.join(_EMBEDDER_MODELS)}）")
    if reranker not in _RERANKER_MODELS:
        raise SystemExit(f"未知 reranker：{reranker}（可选：{', '.join(_RERANKER_MODELS)}）")
    embedding_backend = None
    reranker_backend = None
    if embedder != "hash" or reranker != "lexical":
        from .neural import CrossEncoderReranker, SentenceTransformerEmbedder

        if embedder != "hash":
            embedding_backend = SentenceTransformerEmbedder(
                _EMBEDDER_MODELS[embedder], device=device
            )
        if reranker != "lexical":
            reranker_backend = CrossEncoderReranker(_RERANKER_MODELS[reranker], device=device)
    pipeline = RagPipeline(
        embedder=embedding_backend,
        reranker=reranker_backend or LexicalReranker(),
        index_backend=index_backend,
        milvus_uri=milvus_uri,
        milvus_token=milvus_token,
        milvus_collection=milvus_collection,
    )
    documents = load_corpus(corpus)
    chunk_count = pipeline.index(documents)
    print(
        f"indexed {len(documents)} documents into {chunk_count} chunks from {corpus} "
        f"(embedder={embedder}, reranker={reranker})",
        file=sys.stderr,
    )
    return pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docrag", description="Evaluable RAG toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask a question against a local corpus")
    ask.add_argument("question")
    ask.add_argument("--corpus", default="data/corpus")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    ask.add_argument("--no-rerank", action="store_true")
    ask.add_argument("--embedder", choices=list(_EMBEDDER_MODELS), default="hash")
    ask.add_argument("--reranker", choices=list(_RERANKER_MODELS), default="lexical")
    ask.add_argument("--device", default=None, help="torch device, e.g. mps / cpu / cuda")
    ask.add_argument("--index-backend", choices=["numpy", "faiss", "milvus"], default="numpy")
    ask.add_argument("--milvus-uri", default=None, help="Milvus endpoint (or DOCRAG_MILVUS_URI)")
    ask.add_argument("--milvus-token", default=None, help="optional Milvus token")
    ask.add_argument("--milvus-collection", default="docrag_chunks")
    ask.add_argument("--save-index", default="", help="write the loaded/indexed chunks to a JSON index file")
    ask.add_argument("--json", action="store_true")

    evaluate = sub.add_parser("eval", help="run the retrieval evaluation suite")
    evaluate.add_argument("--corpus", default="data/corpus")
    evaluate.add_argument("--eval-set", default="data/eval_set.jsonl")
    evaluate.add_argument("--output", default="")
    evaluate.add_argument("--embedder", choices=list(_EMBEDDER_MODELS), default="hash")
    evaluate.add_argument("--reranker", choices=list(_RERANKER_MODELS), default="lexical")
    evaluate.add_argument("--device", default=None, help="torch device, e.g. mps / cpu / cuda")
    evaluate.add_argument("--index-backend", choices=["numpy", "faiss", "milvus"], default="numpy")
    evaluate.add_argument("--milvus-uri", default=None, help="Milvus endpoint (or DOCRAG_MILVUS_URI)")
    evaluate.add_argument("--milvus-token", default=None, help="optional Milvus token")
    evaluate.add_argument("--milvus-collection", default="docrag_chunks")
    evaluate.add_argument("--save-index", default="", help="write the loaded/indexed chunks to a JSON index file")

    answer_eval = sub.add_parser(
        "eval-answers", help="run the answer-level evaluation suite (citations, refusal, faithfulness)"
    )
    answer_eval.add_argument("--corpus", default="data/corpus")
    answer_eval.add_argument("--eval-set", default="data/answer_eval_set.jsonl")
    answer_eval.add_argument("--output", default="")
    answer_eval.add_argument("--mode", choices=["extractive", "llm", "both"], default="extractive")
    answer_eval.add_argument("--embedder", choices=list(_EMBEDDER_MODELS), default="hash")
    answer_eval.add_argument("--reranker", choices=list(_RERANKER_MODELS), default="lexical")
    answer_eval.add_argument("--device", default=None, help="torch device, e.g. mps / cpu / cuda")
    answer_eval.add_argument("--index-backend", choices=["numpy", "faiss", "milvus"], default="numpy")
    answer_eval.add_argument("--milvus-uri", default=None, help="Milvus endpoint (or DOCRAG_MILVUS_URI)")
    answer_eval.add_argument("--milvus-token", default=None, help="optional Milvus token")
    answer_eval.add_argument("--milvus-collection", default="docrag_chunks")
    answer_eval.add_argument("--save-index", default="", help="write the loaded/indexed chunks to a JSON index file")

    pdf_eval = sub.add_parser(
        "eval-pdf", help="evaluate PDF page / table / figure unit retrieval"
    )
    pdf_eval.add_argument("--corpus", default="data/pdf_corpus")
    pdf_eval.add_argument("--eval-set", default="data/pdf_eval_set.jsonl")
    pdf_eval.add_argument("--output", default="")
    pdf_eval.add_argument("--embedder", choices=list(_EMBEDDER_MODELS), default="hash")
    pdf_eval.add_argument("--reranker", choices=list(_RERANKER_MODELS), default="lexical")
    pdf_eval.add_argument("--device", default=None, help="torch device, e.g. mps / cpu / cuda")
    pdf_eval.add_argument("--index-backend", choices=["numpy", "faiss", "milvus"], default="numpy")
    pdf_eval.add_argument("--milvus-uri", default=None, help="Milvus endpoint (or DOCRAG_MILVUS_URI)")
    pdf_eval.add_argument("--milvus-token", default=None, help="optional Milvus token")
    pdf_eval.add_argument("--milvus-collection", default="docrag_chunks")
    pdf_eval.add_argument("--save-index", default="", help="write the loaded/indexed chunks to a JSON index file")

    args = parser.parse_args(argv)
    pipeline = _build_pipeline(
        args.corpus,
        embedder=args.embedder,
        reranker=args.reranker,
        device=args.device,
        index_backend=args.index_backend,
        milvus_uri=args.milvus_uri,
        milvus_token=args.milvus_token,
        milvus_collection=args.milvus_collection,
    )
    if args.save_index:
        pipeline.save_index(args.save_index)
        print(f"saved {len(pipeline.chunks)} chunks to {args.save_index}", file=sys.stderr)
    if args.command == "ask":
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
                location = ""
                if citation.page is not None:
                    location = f" · p.{citation.page}"
                    if citation.bbox:
                        location += " bbox=" + ",".join(f"{v:.1f}" for v in citation.bbox)
                print(
                    f"[{citation.index}] {citation.title}{heading} ({citation.chunk_id}){location}"
                )
        return 0

    if args.command == "eval-pdf":
        samples = load_pdf_eval_set(args.eval_set)
        report = evaluate_pdf_retrieval(
            pipeline,
            samples,
            meta={
                "corpus": str(args.corpus),
                "eval_set": str(args.eval_set),
                "embedder": args.embedder,
                "reranker": args.reranker,
                "device": args.device or "auto",
                "index_backend": args.index_backend,
            },
        )
        text = json.dumps(report, ensure_ascii=False, indent=2)
        print(text)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        return 0

    if args.command == "eval-answers":
        llm = OpenAICompatibleLLM.from_env() if args.mode in {"llm", "both"} else None
        if args.mode in {"llm", "both"} and llm is None:
            print(
                "LLM 模式需要设置 DOCRAG_LLM_BASE_URL 与 DOCRAG_LLM_MODEL；"
                "离线抽取式基线请使用 --mode extractive。",
                file=sys.stderr,
            )
            return 2
        pipeline.llm = llm
        samples = load_answer_eval_set(args.eval_set)
        modes = ("extractive", "llm") if args.mode == "both" else (args.mode,)
        report = evaluate_answers(
            pipeline,
            samples,
            modes=modes,
            meta={
                "embedder": args.embedder,
                "reranker": args.reranker,
                "device": args.device or "auto",
                "index_backend": args.index_backend,
                "answer_mode": args.mode,
                "llm_model": getattr(llm, "model", None),
            },
        )
        text = json.dumps(report, ensure_ascii=False, indent=2)
        print(text)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        return 0

    rows = load_eval_set(args.eval_set)
    report = evaluate_pipeline(
        pipeline,
        rows,
        meta={
            "embedder": args.embedder,
            "reranker": args.reranker,
            "device": args.device or "auto",
            "index_backend": args.index_backend,
        },
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
