# docrag

**一个可评测、可溯源的中文 RAG 检索问答工具包**：结构感知分块 → BM25 + 向量 RRF 融合 → 重排 → 带引用的回答，附 FastAPI 服务与 Recall@K / MRR 评测脚本。不配置任何 API Key，也可以完整离线运行。

> 这是面向个人开源的工程练习项目，演示语料（`data/corpus/`）是为本仓库原创编写的合成知识，**不是任何机构或公司的真实文档/代码**。指标仅用于回归验证，不代表生产效果。

## 为什么做这个项目

简历里我最想讲清楚的 RAG 能力是：**检索链路可拆解、每次改动可评测、回答能回到原文**。这个仓库把这三件事做成一个约 1200 行（含注释与类型标注）的最小系统：

- **结构感知分块**：按 Markdown 标题层级切分，保留 `heading_path`，超长章节再按句子边界做带重叠的窗口切分，引用可以精确落到「文档 → 章节」。
- **三路检索**：Okapi BM25、TF-IDF 特征哈希向量、两者经 RRF（Reciprocal Rank Fusion）融合；可分别开关做消融。
- **第二阶段重排**：`LexicalReranker` 用词项覆盖、bigram 覆盖、标题覆盖与精确短语打分的透明基线；`rerank()` 接口与神经重排器一致，可直接替换。
- **引用式回答**：有 LLM 时走 OpenAI 兼容 `/chat/completions`，无 LLM 或调用失败时降级为抽取式回答，仍然带 `[编号]` 引用与原文片段。
- **评测闭环**：26 条标准查询 + 12 条口语化改写查询，统一 qrels 输出 Recall@1/3/5、MRR 与平均检索耗时，结果落在 `eval/*.json`。
- **工程交付**：FastAPI（`/v1/documents`、`/v1/search`、`/v1/qa`）、CLI、pytest（16 个用例）、Dockerfile。

## 30 秒上手

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1) 命令行问答（离线、抽取式、带引用）
docrag ask --corpus data/corpus "最大回撤如何计算？"

# 2) 跑检索评测
docrag eval --eval-set data/eval_set.jsonl       --output eval/results_standard.json
docrag eval --eval-set data/eval_set_hard.jsonl  --output eval/results_hard.json

# 3) 启动 HTTP 服务
uvicorn docrag.api:app --port 8000
pytest
```

默认的向量通道是 `HashingEmbedder`（中文 bigram/英文词的 TF-IDF 符号哈希，2048 维），**它只是让混合检索与评测流程完全离线可跑的基线，不是语义模型**。接生产模型时实现同样的 `fit / embed / embed_query` 即可，索引与评测代码不用动。

## 架构

```mermaid
flowchart LR
    A[Markdown / TXT / JSONL] --> B[loaders]
    B --> C[chunk_document<br/>标题层级 + 句子边界窗口]
    C --> D1[BM25Index]
    C --> D2[VectorIndex<br/>HashingEmbedder]
    D1 --> E[HybridRetriever<br/>RRF 融合]
    D2 --> E
    E --> F[LexicalReranker<br/>可选第二阶段]
    F --> G[RagPipeline]
    G --> H[extractive answer<br/>离线降级]
    G --> I[OpenAI-compatible LLM]
    G --> J[FastAPI / CLI]
    G --> K[evaluation<br/>Recall@K · MRR · latency]
```

### 目录

```text
docrag/
  types.py          Document / Chunk / SearchHit / Answer / Citation
  text.py           NFKC 归一化、中文 bigram + 英文词分词、分句
  loaders.py        Markdown / TXT 目录、JSONL 加载
  chunking.py       结构感知分块 + 长章节滑窗
  embedding.py      HashingEmbedder 离线向量基线
  index.py          BM25Index / VectorIndex / LexicalReranker / HybridRetriever
  llm.py            OpenAI 兼容客户端（纯标准库 urllib）
  pipeline.py       检索 → 引用 → 回答（含失败降级）
  evaluation.py     qrels 加载、Recall@K / MRR、各基线对比
  api.py            FastAPI 应用工厂
  __main__.py       docrag ask / docrag eval
data/               合成演示语料（8 篇）与两套评测查询
eval/               已记录的结果 JSON
tests/              16 个单测/接口测试
```

## 检索评测（真实记录）

环境：Apple M4 Pro / macOS 27.3.1 / Python 3.12.8 / numpy 2.5.5。语料为 8 篇原创合成文档，切为 40 个 chunk；qrels 标到「文档 + 章节」粒度，命中即视为相关。

**标准集（26 条，接近文档用语）**

| 配置 | Recall@1 | Recall@3 | Recall@5 | MRR | 平均检索耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 0.036 ms |
| vector | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 0.035 ms |
| hybrid | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 0.085 ms |
| hybrid + rerank | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 1.184 ms |

**困难集（12 条口语化改写，词面重叠更少）**

| 配置 | Recall@1 | Recall@3 | Recall@5 | MRR | 平均检索耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.5833 | 1.0000 | 1.0000 | 0.7639 | 0.042 ms |
| vector | 0.4167 | 0.7500 | 0.8333 | 0.5903 | 0.039 ms |
| hybrid | 0.5833 | 0.8333 | 1.0000 | 0.7500 | 0.080 ms |
| hybrid + rerank | 0.5833 | **0.9167** | 1.0000 | **0.7569** | 1.288 ms |

可以从表里读出的结论，而不是包装出来的“提升”：

1. 标准集上四种配置几乎饱和，说明**这批查询太容易，不能证明任何组件更强**，它只是回归冒烟集。
2. 困难集上哈希向量的 R@3 只有 0.75，因为它只捕捉词面重叠、不具备真正语义能力；生产应换成 BGE/M3E 等中文 embedding。
3. 在困难集上，重排把 hybrid 的 R@3 从 0.8333 提到 0.9167（+1 条命中），MRR 0.7500 → 0.7569，代价是平均延迟 0.080 → 1.288 ms。**12 条样本的 1 条差异不足以做显著性结论**，这也是我把评测脚本开放出来、而不是只写一个漂亮数字的原因。

复现：`docrag eval --eval-set data/eval_set_hard.jsonl`；原始数值见 [`eval/results_hard.json`](eval/results_hard.json) 与 [`eval/results_standard.json`](eval/results_standard.json)。

## HTTP API

```bash
# 写入文档（会替换当前内存索引）
curl -s localhost:8000/v1/documents -H 'content-type: application/json' -d '{
  "documents": [{"doc_id": "risk", "title": "风险指标",
    "text": "# 风险指标\n\n## 最大回撤\n最大回撤衡量净值从历史高点到随后低点的最大跌幅。"}]
}'

# 检索
curl -s localhost:8000/v1/search -H 'content-type: application/json' \
  -d '{"query": "最大回撤怎么衡量", "top_k": 3, "mode": "hybrid", "rerank": true}'

# 引用式问答（use_llm=false 时强制抽取式）
curl -s localhost:8000/v1/qa -H 'content-type: application/json' \
  -d '{"query": "最大回撤怎么衡量", "top_k": 3, "use_llm": false}'
```

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/healthz` | 版本与当前 chunk 数 |
| POST | `/v1/documents` | 批量写入文档并重建内存索引 |
| POST | `/v1/search` | `mode ∈ {hybrid, bm25, vector}`，`rerank` 开关 |
| POST | `/v1/qa` | 返回 `answer`、`mode`、`citations[]`；未先写入文档返回 409 |

`/v1/qa` 返回结构：

```json
{
  "query": "最大回撤怎么衡量",
  "answer": "根据资料：最大回撤衡量样本区间内资产净值从历史高点到随后低点的最大跌幅。 [1]",
  "mode": "extractive",
  "citations": [{"index": 1, "chunk_id": "03_risk_metrics#001", "doc_id": "03_risk_metrics",
                 "title": "风险指标", "heading_path": "最大回撤", "score": 0.4105, "text": "..."}],
  "latency_ms": 0.42
}
```

### 接入 LLM（可选）

任意 OpenAI 兼容端点（vLLM、Ollama、DashScope、OpenAI 等）：

```bash
export DOCRAG_LLM_BASE_URL="http://localhost:8001/v1"
export DOCRAG_LLM_API_KEY="sk-..."      # 本地服务可留空
export DOCRAG_LLM_MODEL="qwen2.5-7b-instruct"
uvicorn docrag.api:app --port 8000
```

调用失败会**自动降级**为抽取式回答并把 `mode` 标为 `extractive`，不会把异常栈暴露给调用方；prompt 中明确要求“仅依据编号资料回答、结论后标 `[n]`、资料不足说无法确认”。

## 设计取舍与已知边界

- **为什么自己写 BM25 / 哈希向量而不是直接上 FAISS + 神经模型**：为了让 `git clone` 后没有 GPU、没有模型下载、没有 API Key 也能跑通完整评测，把检索、融合、重排、评测拆开看清每一层；生产替换点都留在接口层。
- **分块不是越短越好**：默认 `max_chars=420, overlap=60`，在「章节语义完整」与「窗口不过长」之间取值；超长章节按句切、携带上一窗口尾部整句作为重叠，避免把一句话截断。
- **重排是词面基线**：`LexicalReranker` 不等于 cross-encoder。它可解释、零下载，但在纯同义改写上会失效——这正是表中 vector/rerank 数字要说明的事。
- **未做**：OCR/版面解析（扫描 PDF、图表混排）、持久化向量库（Milvus/FAISS）、多租户与鉴权、流式输出、并发压测、真实 LLM 的端到端答案评测。这些是下一步，不是本仓库已宣称完成的能力。

## Roadmap

- [ ] 接入 BGE / M3E embedding 与 bge-reranker，并保留离线基线做 A/B
- [ ] FAISS / Milvus 索引适配器与 JSON 持久化
- [ ] PDF 版面解析接入，把图表单独归档为可检索单元
- [ ] 答案级评测：引用正确率、无答案拒答率、忠实度
- [ ] Docker 镜像与 GitHub Actions CI

## License

[MIT](LICENSE) © 2026 Chenglin Du
