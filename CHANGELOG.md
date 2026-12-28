# Changelog

## Unreleased

## v0.5.0 — 2026-12-29

### Added

- Optional `MilvusVectorIndex` (`pymilvus` extra) implementing the same `fit/search` contract as numpy/FAISS; L2-normalized inner-product search, collection replacement on refit, configurable URI/token/collection.
- `index_backend="milvus"` support in `HybridRetriever`, `RagPipeline`, and CLI plus `--milvus-uri` / `--milvus-token` / `--milvus-collection`.
- `docker-compose.milvus.yml` standalone example (etcd + MinIO + Milvus 2.4.15).
- JSON index persistence: `RagPipeline.save_index()` / `load_index()` and CLI `--save-index`; format v1 stores chunks, metadata and non-secret settings.
- Tests for Milvus adapter contract/ranking parity, refit idempotence, missing fit error, JSON round-trip, bad format version. Total 31 tests.

### Notes

- Tests exercise the Milvus adapter through an injected fake client; real-server recall/latency results are not committed because no live Milvus benchmark was run. Reproduce with `docrag eval --index-backend milvus ...`.
- `docker compose -f docker-compose.milvus.yml config -q` passes.

## v0.4.0 — 2026-12-29

### Added

- Answer-level evaluation module `docrag/answer_evaluation.py` with `docrag eval-answers` CLI and `--mode extractive | llm | both`.
- Metrics: key-point recall, citation accuracy, refusal accuracy / precision / recall, confusion matrix and claim-level faithfulness.
- Synthetic answer evaluation set `data/answer_eval_set.jsonl`: 20 queries (16 answerable with 37 required points + 4 refusal traps), with JSONL validation.
- Recorded offline baseline `eval/results_answer_extractive.json` and end-to-end tests (`tests/test_answer_evaluation.py`).

### Results (offline extractive baseline)

- Key-point recall 28/37 = 0.7568; citation accuracy 16/20 = 0.8000; faithfulness 20/20 = 1.0000.
- Refusal accuracy 16/20 = 0.8000 with recall 0 (all 4 traps answered), showing lexical retrieval never triggers no-answer.
- These are regression baselines on 8 synthetic documents, not statistically conclusive benchmarks.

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
