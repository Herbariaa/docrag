# docrag

面向中文文档的检索增强问答（RAG）工具包，包含文档加载与分块、BM25 与向量混合检索、RRF 融合、重排接口、带引用的回答，以及 FastAPI 服务和一套检索评测脚本。

默认配置不依赖外部模型或 API Key，安装后即可用仓库自带的示例语料运行。

> `data/corpus/` 中的文档和查询是为本项目编写的合成示例，不来自任何真实机构。仓库中的评测数字只用于验证当前实现和做回归对比。

## 功能

- **文档加载**：支持 Markdown、TXT 目录和 JSONL 文件。
- **结构感知分块**：按 Markdown 标题层级切分并保留 `heading_path`；超长章节按句子边界继续切分，保留窗口重叠。
- **混合检索**：Okapi BM25 与 TF-IDF 特征哈希向量两路召回，使用 RRF（Reciprocal Rank Fusion）融合；支持 `bm25`、`vector`、`hybrid` 三种模式。
- **重排**：内置词面重排器 `LexicalReranker`（词项覆盖、bigram 覆盖、标题匹配、精确短语）；`rerank()` 接口可与 cross-encoder 等模型对接。
- **带引用的回答**：配置 OpenAI 兼容接口时由 LLM 生成回答；未配置或调用失败时使用抽取式回答。两种模式都会返回编号引用和原文片段。
- **评测**：附带 26 条常规查询和 12 条改写查询及对应 qrels，输出 Recall@1/3/5、MRR 和平均检索耗时。
- **服务与测试**：FastAPI 提供文档写入、检索、问答和健康检查接口；包含命令行工具、Dockerfile、GitHub Actions CI 和 pytest 测试。

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## 使用

### 命令行

```bash
# 离线问答（抽取式，带引用）
docrag ask --corpus data/corpus "最大回撤如何计算？"

# 检索评测
docrag eval --eval-set data/eval_set.jsonl       --output eval/results_standard.json
docrag eval --eval-set data/eval_set_hard.jsonl  --output eval/results_hard.json

# 运行测试
pytest
```

### HTTP 服务

```bash
uvicorn docrag.api:app --port 8000
```

```bash
# 写入文档（会替换当前内存索引）
curl -s localhost:8000/v1/documents -H 'content-type: application/json' -d '{
  "documents": [{"doc_id": "risk", "title": "风险指标",
    "text": "# 风险指标\n\n## 最大回撤\n最大回撤衡量净值从历史高点到随后低点的最大跌幅。"}]
}'

# 检索
curl -s localhost:8000/v1/search -H 'content-type: application/json' \
  -d '{"query": "最大回撤怎么衡量", "top_k": 3, "mode": "hybrid", "rerank": true}'

# 问答（use_llm=false 时强制使用抽取式回答）
curl -s localhost:8000/v1/qa -H 'content-type: application/json' \
  -d '{"query": "最大回撤怎么衡量", "top_k": 3, "use_llm": false}'
```

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/healthz` | 版本与当前 chunk 数 |
| POST | `/v1/documents` | 批量写入文档并重建内存索引 |
| POST | `/v1/search` | `mode ∈ {hybrid, bm25, vector}`，`rerank` 开关 |
| POST | `/v1/qa` | 返回 `answer`、`mode`、`citations[]`；未先写入文档返回 409 |

`/v1/qa` 返回示例：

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

支持任意 OpenAI 兼容接口（vLLM、Ollama、DashScope、OpenAI 等）：

```bash
export DOCRAG_LLM_BASE_URL="http://localhost:8001/v1"
export DOCRAG_LLM_API_KEY="sk-..."      # 本地服务可留空
export DOCRAG_LLM_MODEL="qwen2.5-7b-instruct"
uvicorn docrag.api:app --port 8000
```

调用失败时会降级为抽取式回答，`mode` 返回 `extractive`。提示词要求模型只根据编号资料回答、在结论后标注 `[n]`、资料不足时说明无法确认。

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

```text
docrag/
  types.py          Document / Chunk / SearchHit / Answer / Citation
  text.py           NFKC 归一化、中文 bigram + 英文词分词、分句
  loaders.py        Markdown / TXT 目录、JSONL 加载
  chunking.py       结构感知分块 + 长章节滑窗
  embedding.py      HashingEmbedder 离线向量基线
  index.py          BM25Index / VectorIndex / LexicalReranker / HybridRetriever
  llm.py            OpenAI 兼容客户端（标准库 urllib）
  pipeline.py       检索 → 引用 → 回答（含失败降级）
  evaluation.py     qrels 加载、Recall@K / MRR、各基线对比
  api.py            FastAPI 应用工厂
  __main__.py       docrag ask / docrag eval
data/               示例语料（8 篇）与两套评测查询
eval/               已记录的结果 JSON
tests/              16 个单元/接口测试
```

## 评测结果

环境：Apple M4 Pro / macOS 27.3.1 / Python 3.12.8 / numpy 2.5.5。语料为 8 篇合成文档，共切分为 40 个 chunk；qrels 标到「文档 + 章节」粒度，命中对应章节即视为相关。

**标准集（26 条，接近文档用语）**

| 配置 | Recall@1 | Recall@3 | Recall@5 | MRR | 平均检索耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 0.036 ms |
| vector | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 0.035 ms |
| hybrid | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 0.085 ms |
| hybrid + rerank | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 1.184 ms |

**改写查询集（12 条，口语化改写，词面重叠更少）**

| 配置 | Recall@1 | Recall@3 | Recall@5 | MRR | 平均检索耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.5833 | 1.0000 | 1.0000 | 0.7639 | 0.042 ms |
| vector | 0.4167 | 0.7500 | 0.8333 | 0.5903 | 0.039 ms |
| hybrid | 0.5833 | 0.8333 | 1.0000 | 0.7500 | 0.080 ms |
| hybrid + rerank | 0.5833 | 0.9167 | 1.0000 | 0.7569 | 1.288 ms |

说明：

1. 标准集上四种配置都接近 1.0，区分度不足，主要作为回归冒烟测试。
2. 向量通道是特征哈希，只捕捉词面重叠，在改写查询上的 Recall@3 为 0.75。替换为 BGE、M3E 等语义 embedding 后，应在同一评测集上重新对比。
3. 在 12 条改写查询上，重排使 hybrid 的 Recall@3 从 0.8333 提高到 0.9167（多命中 1 条），MRR 从 0.7500 变为 0.7569，平均检索耗时从 0.080 ms 增加到 1.288 ms。样本量较小，这一差异仅作参考。

复现命令：`docrag eval --eval-set data/eval_set_hard.jsonl`。原始数值见 [`eval/results_hard.json`](eval/results_hard.json) 与 [`eval/results_standard.json`](eval/results_standard.json)。

## 设计说明

- 向量通道使用 `HashingEmbedder`：中文 bigram 与英文词的 TF-IDF 符号哈希，2048 维、L2 归一化。它的目的是让混合检索和评测流程在没有 GPU、没有模型下载、没有 API Key 的环境下也能完整运行。替换成其他 embedding 时，实现相同的 `fit / embed / embed_query` 即可。
- 分块默认 `max_chars=420, overlap=60`。标题层级作为语义边界，超长章节按句切分，并携带上一窗口的尾部整句作为重叠。
- `LexicalReranker` 是基线重排器，不等同于 cross-encoder。它的分数由词项覆盖率（0.42）、bigram 覆盖率（0.28）、标题覆盖率（0.18）和精确短语命中（0.12）组成，在纯同义改写上效果有限。
- 未实现：OCR 与版面解析、持久化向量库（FAISS / Milvus）、多租户与鉴权、流式输出、并发压测、答案级评测。

## Roadmap

- [ ] 接入 BGE / M3E embedding 与 bge-reranker，在现有评测集上做 A/B 对比
- [ ] FAISS / Milvus 索引适配与 JSON 持久化
- [ ] PDF 版面解析接入，将图表单独归档为可检索单元
- [ ] 答案级评测：引用正确率、拒答率、忠实度

## License

[MIT](LICENSE) © 2026 Chenglin Du
