# Changelog

## Unreleased

- [ ] Answer-level evaluation: citation correctness, refusal rate and faithfulness (#3)
- [ ] Milvus index adapter and JSON persistence (#4)

## v0.3.0 — 2026-12-27

### Added

- Optional `FAISSVectorIndex` (`docrag/faiss_index.py`): `IndexFlatIP` and `IndexIVFFlat`, same `fit/search` interface as `VectorIndex`.
- `RagPipeline` / `HybridRetriever` / CLI `--index-backend {numpy,faiss}`.
- FAISS-backed hard-set evaluation result (`eval/results_faiss_hard.json`) and tests comparing numpy vs FAISS rankings.
- On 12-query hard set / 40 chunks: identical metrics to numpy; vector latency 0.039 → 0.132 ms (overhead dominates at this scale).

## v0.2.0 — 2026-12-27

### Added

- Optional neural retrieval module (`docrag/neural.py`):
  - `SentenceTransformerEmbedder` for `BAAI/bge-small-zh-v1.5`
  - `CrossEncoderReranker` for `BAAI/bge-reranker-base`
  - Both keep the existing `fit / embed / embed_query` and `rerank` interfaces.
- CLI options `--embedder {hash,bge-small}`, `--reranker {lexical,bge-base}`, `--device` for `docrag ask` / `docrag eval`.
- Evaluation reports now record the embedder/reranker/device configuration.
- Raw A/B results: `eval/results_bge_hard.json` and `eval/results_bge_standard.json`.
- Tests for the neural adapters using injected fake models (no model download required).

### Results (12-query hard set)

- BGE hybrid (RRF): Recall@1 0.5833 → 0.9167, MRR 0.7500 → 0.9444 versus hashed hybrid.
- `bge-reranker-base` did not improve this small synthetic set (Recall@3 1.0000 → 0.8333, latency ~581 ms); the default remains the lexical reranker.

### Notes

- `sentence-transformers` / `torch` are optional (`pip install -e ".[neural]"`); the offline path is unchanged without them.
- The evaluation sets are small (12 and 26 queries); results are directional, not statistically conclusive.

## v0.1.0 — 2026-12-26

- Initial public release: structure-aware chunking, BM25 + hashed-vector RRF, lexical reranker, citation-first answers, FastAPI service, evaluation harness and 16 tests.
