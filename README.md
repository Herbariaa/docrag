# docrag

面向中文文档的检索增强问答（RAG）工具包，包含文档加载与分块、BM25 与向量混合检索、RRF 融合、重排接口、带引用的回答，以及 FastAPI 服务和一套检索评测脚本。

默认配置不依赖外部模型或 API Key，安装后即可用仓库自带的示例语料运行；同时提供可选的 BGE 语义向量与 cross-encoder 重排接入。

> `data/corpus/` 中的文档和查询是为本项目编写的合成示例，不来自任何真实机构。仓库中的评测数字只用于验证当前实现和做回归对比。

## 功能

- **文档加载**：支持 Markdown、TXT 目录和 JSONL 文件；可选 `pdf` extra 提供 PDF 版面解析（页码、bbox、阅读顺序、标题层级、段落、列表、表格、图表题注）。
- **结构感知分块**：按 Markdown 标题层级切分并保留 `heading_path`；超长章节按句子边界继续切分，保留窗口重叠。
- **混合检索**：Okapi BM25 与 TF-IDF 特征哈希向量两路召回，使用 RRF（Reciprocal Rank Fusion）融合；支持 `bm25`、`vector`、`hybrid` 三种模式。
- **重排**：内置词面重排器 `LexicalReranker`（词项覆盖、bigram 覆盖、标题匹配、精确短语）；`rerank()` 接口可与 cross-encoder 等模型对接。
- **带引用的回答**：配置 OpenAI 兼容接口时由 LLM 生成回答；未配置或调用失败时使用抽取式回答。两种模式都会返回编号引用和原文片段。
- **PDF 表格/图表独立检索与引用定位**（v0.6.0）：表格转 Markdown + JSON 行单元，含题注的图/表成为独立 chunk，引用带 `page`、`bbox`、`block_type`、`caption`，CLI 显示 `p.1 bbox=…`，并附 10 条 PDF 版面检索评测与回归测试。
- **评测**：附带 26 条常规查询和 12 条改写查询及对应 qrels，输出 Recall@1/3/5、MRR 和平均检索耗时。
- **服务与测试**：FastAPI 提供文档写入、检索、问答和健康检查接口；包含命令行工具、Dockerfile、GitHub Actions CI 和 pytest 测试。

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 可选：PDF 版面解析（PyMuPDF）。不安装时其余功能与测试完全不受影响。
pip install -e ".[pdf]"
```

## 使用

### 命令行

```bash
# 离线问答（抽取式，带引用）
docrag ask --corpus data/corpus "最大回撤如何计算？"

# 检索评测
docrag eval --eval-set data/eval_set.jsonl       --output eval/results_standard.json
docrag eval --eval-set data/eval_set_hard.jsonl  --output eval/results_hard.json

# 答案级评测（离线抽取式基线；也可用 --mode llm / both）
docrag eval-answers --mode extractive --output eval/results_answer_extractive.json

# PDF 版面解析：合成示例语料已随仓库提供，也可重新生成
python scripts/build_pdf_demo.py
docrag ask --corpus data/pdf_corpus "业绩比较基准是什么？"
docrag ask --corpus data/pdf_corpus "近三年基金净值走势图说明了什么？"
# PDF 页面/表格/图表检索评测
docrag eval-pdf --corpus data/pdf_corpus --eval-set data/pdf_eval_set.jsonl \
  --output eval/results_pdf.json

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
    A2[可选 PDF] --> B2[pdf_loader<br/>PyMuPDF 版面块 + page/bbox]
    B2 --> B
    B --> C[chunk_document<br/>标题层级 + 句子边界窗口<br/>表格/图独立单元]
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
    G --> K2[pdf_evaluation<br/>page / block_type / bbox]
```

```text
docrag/
  types.py          Document / Chunk / SearchHit / Answer / Citation
  text.py           NFKC 归一化、中文 bigram + 英文词分词、分句
  loaders.py        Markdown / TXT 目录、JSONL 加载；.pdf 自动委派
  pdf_loader.py     可选 PDF 版面解析（PyMuPDF）：页/bbox/标题/列表/表格/图题注
  chunking.py       结构感知分块 + 长章节滑窗 + 版面块独立分块
  embedding.py      HashingEmbedder 离线向量基线
  index.py          BM25Index / VectorIndex / LexicalReranker / HybridRetriever
  faiss_index.py    可选 FAISS 向量索引（Flat / IVF）
  milvus_index.py   可选 Milvus 向量索引（pymilvus MilvusClient）
  llm.py            OpenAI 兼容客户端（标准库 urllib）
  pipeline.py       检索 → 引用 → 回答（含失败降级）
  evaluation.py     qrels 加载、Recall@K / MRR、各基线对比
  answer_evaluation.py  答案级评测：要点召回、引用正确率、拒答准确率/精确率/召回率、忠实度
  pdf_evaluation.py PDF 版面评测：页码/单元类型/bbox 覆盖率/图表召回
  pdf_demo.py       合成 PDF 报告生成器（脚本入口 scripts/build_pdf_demo.py）
  api.py            FastAPI 应用工厂
  __main__.py       docrag ask / docrag eval / docrag eval-answers / docrag eval-pdf
data/               示例语料（8 篇 markdown）、PDF 合成语料、检索/答案/PDF 评测集
docs/pdf.md         PDF 版面解析能力、评测、精度限制与 OCR 边界
eval/               已记录的结果 JSON（含 results_pdf.json）
tests/              54 个通过的测试（另 1 个 faiss 用例在未装 faiss 时跳过）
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

## 答案级评测

检索指标（Recall@K / MRR）只衡量“找没找到材料”，不衡量最终回答。`docrag eval-answers` 在这个示例语料上进一步检查答案本身：

- **要点召回（key-point recall）**：预设必需要点（支持 `|` 分隔同义写法），逐条检查回答是否覆盖；回答级分数为命中要点数 / 要点总数。
- **引用正确率（citation accuracy）**：每个回答必须至少有一个“引用标记 ↔ `citations` 列表下标”一致，且至少一个被引用 chunk 的 `doc_id` 与 `heading_path` 落在该题标注的 evidence 内。
- **拒答准确率（refusal accuracy）**：回答是否使用无答案模式或明确的拒答措辞；同时报告精确率、召回率以及 TP/TN/FP/FN。
- **忠实度（faithfulness）**：把回答切成句子并去掉引用标记，句子中的有效 token 若至少 60% 出现在该回答引用的 chunk 原文中，则视为有引用支撑；无引用标记的陈述计为不忠实。

评测集 [`data/answer_eval_set.jsonl`](data/answer_eval_set.jsonl) 共 20 题：16 道有据可答（a01–a16）+ 4 道应在资料不足时拒答的诱饵题（r01–r04），有据题共 37 个要点。behavior 标签是人工设定的期望，要与模型实际输出分开看。

**离线抽取式基线**（`hash` embedding + `numpy` 索引 + `lexical` rerank；环境同上）：

| 指标 | 结果 |
| --- | ---: |
| 要点召回 | 28 / 37 = 0.7568 |
| 引用正确率 | 16 / 20 = 0.8000 |
| 拒答准确率 | 16 / 20 = 0.8000 |
| 拒答精确率 / 召回率 | 0.0000 / 0.0000 |
| 拒答混淆矩阵 | TP=0, TN=16, FP=0, FN=4 |
| 忠实度 | 20 / 20 = 1.0000 |
| 平均端到端延迟 | 1.12 ms |

这个结果暴露了两件事，而不是给基线“打高分”：第一，抽取式回答只摘取首位句，a01/a04/a07 等需要第二、第三句要点的长答案召回不足；第二，词面检索总能返回某个相似 chunk，从未触发 no-answer，所以 4 道诱饵题全部漏拒答（召回率 0）。忠实度 1.0 只说明“抽出来的句子确实来自被引用的 chunk”，不代表答案完整或引用选对了段落——这正是分开报告引用正确率与要点召回的原因。

原始结果见 [`eval/results_answer_extractive.json`](eval/results_answer_extractive.json)。若要用 LLM 生成式回答跑同一套答案级指标，配置 OpenAI 兼容端点后：

```bash
export DOCRAG_LLM_BASE_URL="https://your-endpoint/v1"
export DOCRAG_LLM_MODEL="your-model"
# 可选：DOCRAG_LLM_API_KEY、DOCRAG_LLM_TIMEOUT（默认 60 秒）
docrag eval-answers --mode llm --output eval/results_answer_llm.json
# 同一索引、同一批题上并排跑抽取式与 LLM
docrag eval-answers --mode both --output eval/results_answer_both.json
```

LLM 模式会如实记录模型名；没有真实模型结果时仓库不预填虚构数字。该评测集只覆盖 8 篇合成文档，规模小，适合回归与消融，不足以给出统计显著结论。

## 可选：BGE 语义向量与 cross-encoder 重排

安装可选依赖后，可以把默认的特征哈希向量替换为中文语义 embedding，并在第二阶段使用 cross-encoder 重排：

```bash
pip install -e ".[neural]"

# 语义向量 + BGE 重排
docrag eval --eval-set data/eval_set_hard.jsonl \
  --embedder bge-small --reranker bge-base --device mps \
  --output eval/results_bge_hard.json

# 语义向量 + 词面重排基线
docrag eval --eval-set data/eval_set_hard.jsonl \
  --embedder bge-small --reranker lexical --device mps
```

模型：`BAAI/bge-small-zh-v1.5` 与 `BAAI/bge-reranker-base`；`--embedder` 可选 `hash` / `bge-small`，`--reranker` 可选 `lexical` / `bge-base`。不安装可选依赖时，默认离线路径与测试不受影响。

### 改写集（12 条）上的 A/B 结果

环境：Apple M4 Pro（MPS）/ Python 3.12.8 / sentence-transformers 6.3.0。原始 JSON 见 [`eval/results_bge_hard.json`](eval/results_bge_hard.json) 与 [`eval/results_hard.json`](eval/results_hard.json)。

| 配置 | Recall@1 | Recall@3 | Recall@5 | MRR | 平均检索耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.5833 | 1.0000 | 1.0000 | 0.7639 | 0.048 ms |
| 哈希向量 | 0.4167 | 0.7500 | 0.8333 | 0.5903 | 0.039 ms |
| 哈希混合（RRF） | 0.5833 | 0.8333 | 1.0000 | 0.7500 | 0.080 ms |
| 哈希混合 + 词面重排 | 0.5833 | 0.9167 | 1.0000 | 0.7569 | 1.288 ms |
| BGE 向量 | 0.6667 | 0.9167 | 0.9167 | 0.7778 | 34.573 ms |
| **BGE 混合（RRF）** | **0.9167** | **1.0000** | **1.0000** | **0.9444** | 6.815 ms |
| BGE 混合 + bge-reranker-base | 0.7500 | 0.8333 | 0.9167 | 0.8125 | 581.350 ms |

### 标准集（26 条）上的 A/B 结果

| 配置 | Recall@1 | Recall@3 | Recall@5 | MRR | 平均检索耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 / 哈希混合 | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 0.044–0.085 ms |
| BGE 向量 | 0.9231 | 1.0000 | 1.0000 | 0.9551 | 12.538 ms |
| BGE 混合（RRF） | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 5.103 ms |
| BGE 混合 + bge-reranker-base | 0.9615 | 1.0000 | 1.0000 | 0.9808 | 273.026 ms |

怎么读这组结果：

1. 在口语化改写的困难集上，BGE 混合检索把 Recall@1 从 0.5833 提到 0.9167，MRR 从 0.7500 提到 0.9444；标准集本身已接近饱和，提升空间有限。
2. `bge-reranker-base` 在这 12 条合成查询上没有带来提升，Recall@3 反而从 1.0000 降到 0.8333，延迟增加明显。因此当前默认仍使用词面重排；cross-encoder 需要更大、更贴近真实文档的评测集再决定是否启用。
3. 样本只有 12 / 26 条，以上差异仅作方向性参考，不能做显著性结论。耗时包含首次模型加载与 MPS 预热的影响，不代表服务器性能；同一模型下重复运行会略有波动。

## 可选：FAISS 向量索引

安装可选依赖后可以把 numpy 矩阵换成 FAISS：

```bash
pip install -e ".[faiss]"

docrag eval --eval-set data/eval_set_hard.jsonl \
  --index-backend faiss --output eval/results_faiss_hard.json
```

`FAISSVectorIndex` 支持 `flat`（`IndexFlatIP`）与 `ivf`（`IndexIVFFlat`），接口与 `VectorIndex` 一致，`HybridRetriever` / `RagPipeline` 只需传入 `index_backend="faiss"`。在 12 条改写集、40 个 chunk 的规模下，FAISS 与 numpy 后端的检索指标完全一致（例如 hybrid R@1 0.5833、MRR 0.7500）；向量单路平均延迟从 0.039 ms 变为 0.132 ms，因为数据量太小、FAISS 调用开销占主导。它的价值在于更大语料下的 ANN 索引，而不是当前 40 个 chunk 的演示规模。原始结果见 [`eval/results_faiss_hard.json`](eval/results_faiss_hard.json)。

## 可选：Milvus 向量索引与 JSON 持久化

`MilvusVectorIndex` 实现与内存 `VectorIndex` / `FAISSVectorIndex` 相同的 `fit(texts)` / `search(query, top_k)` 接口，把 L2 归一化后的向量写入 Milvus collection，并用内积（等价 cosine）检索。`HybridRetriever` / `RagPipeline` 传入 `index_backend="milvus"` 即可切换；BM25 与 RRF 逻辑不变。

```bash
# 安装可选依赖
pip install -e ".[milvus]"

# 启动 Milvus standalone（etcd + minio + milvus）
docker compose -f docker-compose.milvus.yml up -d

# 用真实 Milvus 跑同一套检索评测；地址也可用 DOCRAG_MILVUS_URI 配置
docrag eval --eval-set data/eval_set_hard.jsonl \
  --index-backend milvus --milvus-uri http://127.0.0.1:19530 \
  --milvus-collection docrag_hard \
  --output eval/results_milvus_hard.json

# 混合检索问答
docrag ask --index-backend milvus --milvus-collection docrag_chunks "最大回撤如何计算？"
```

配置细节：

- `--milvus-uri` 默认读取 `DOCRAG_MILVUS_URI`（再默认 `http://127.0.0.1:19530`）；`--milvus-token` 默认读取 `DOCRAG_MILVUS_TOKEN`，仅需认证时设置。
- `--milvus-collection` 默认 `docrag_chunks`。`fit()` 会替换目标 collection 以保证重复建索引幂等；不要把无关数据放在同名 collection。
- 未安装 `pymilvus` 时，导入模块不受影响，只有实际选择 Milvus 后端并建索引时才报错并提示安装命令；默认离线路径与现有测试不依赖 Milvus。
- 单测用注入的 fake `MilvusClient` 验证建表参数、幂等替换、归一化与向量排名和 numpy 后端一致；没有真实 Milvus 服务时不会伪造召回率/延迟结果。docker-compose 文件已通过 `docker compose config -q` 校验，真实服务上的评测可按上面命令复现。

**JSON 持久化**：`pipeline.save_index("index.json")` 保存 `format_version`、`top_k / max_chars / overlap / index_backend / embedder_dim` 与所有 chunk（含 metadata）；`RagPipeline.load_index("index.json")` 离线重建 BM25 + hashed 向量并恢复同样的检索排序。也可以通过 CLI 在任意命令追加 `--save-index path.json` 落盘。`load_index` 可选指定 `index_backend="faiss"` 或 `"milvus"` 从同一份 chunk 重建对应向量索引；JSON 中不保存 API Key、Milvus token 等敏感配置。

## 可选：PDF 版面解析、表格/图表独立检索与引用定位（v0.6.0）

安装 `pip install -e ".[pdf]"` 后（唯一新增依赖 PyMuPDF），`.pdf` 文件可由 `load_pdf()` 或 `load_corpus()` 加载为带 **1 起始页码、PDF 点 bbox、阅读顺序** 的版面块：`heading`（PDF 书签或字号层级）、`paragraph`、`list`、`table`（有框线网格 → Markdown + JSON 行）、`figure`（题注 + 图片区域，或纯矢量图表的题注）。分块时表格与图各自成为独立检索单元，`metadata` 带 `page` / `bbox` / `block_type` / `caption`，题注与正文的关联通过正文 chunk 的 `related_captions` 保留。`Citation` 新增可选字段 `page`、`bbox`、`block_type`、`caption`（旧构造方式不变），API `/v1/search`、`/v1/qa` 与 CLI `docrag ask` 均返回/显示页码与定位框，LLM 上下文带 `(第N页)` 标记。

合成 3 页示例语料（2 张表 + 1 张图 + 标题/段落/列表）与 10 条查询的默认离线基线（详见 [docs/pdf.md](docs/pdf.md)）：

| 模式 | Recall@1 | Recall@3 | MRR | Page Acc@1 | BlockType Acc@1 | bbox Cov@1/@3 | 平均耗时 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.70 | 1.00 | 0.85 | 1.00 | 0.70 | 1.00 / 1.00 | 0.018 |
| vector | 0.70 | 1.00 | 0.85 | 1.00 | 0.70 | 1.00 / 1.00 | 0.026 |
| hybrid | 0.70 | 1.00 | 0.85 | 1.00 | 0.70 | 1.00 / 1.00 | 0.043 |
| hybrid+rerank | 0.70 | 1.00 | 0.85 | 1.00 | 0.70 | 1.00 / 1.00 | 0.286 |

所有正确单元都在 top-3，返回命中 100% 带合法 `page`+`bbox`，top-1 页码全部正确；三条「管理费率 / 年度收益率 / 夏普比率」查询的 top-1 是同页正文概述段落、目标表格排第 2，这是词面/哈希向量基线的局限，未针对评测集调参。结果来自 `eval/results_pdf.json`，仅反映合成小样本回归基线。

**OCR 边界**：本版**不含 OCR**。扫描件或纯图片页必须先做 OCR（如 `ocrmypdf`）生成文本层再加载。其他精度限制（无多栏重排、表格仅限有框线网格、题注需 `表 N`/`图 N` 格式、旋转页/CropBox 未变换、加密 PDF 报错等）见 [docs/pdf.md](docs/pdf.md) 的「精度限制与 OCR 边界」。

## 设计说明

- 默认向量通道使用 `HashingEmbedder`：中文 bigram 与英文词的 TF-IDF 符号哈希，2048 维、L2 归一化。它的目的是让混合检索和评测流程在没有 GPU、没有模型下载、没有 API Key 的环境下也能完整运行。替换成其他 embedding 时，实现相同的 `fit / embed / embed_query` 即可。
- 分块默认 `max_chars=420, overlap=60`。标题层级作为语义边界，超长章节按句切分，并携带上一窗口的尾部整句作为重叠。
- `LexicalReranker` 是基线重排器，不等同于 cross-encoder。它的分数由词项覆盖率（0.42）、bigram 覆盖率（0.28）、标题覆盖率（0.18）和精确短语命中（0.12）组成，在纯同义改写上效果有限。
- PDF 版面解析是离线启发式基线（PyMuPDF 文本块 + `find_tables()` + 题注模式），不是深度学习版面模型：阅读顺序按块 bbox 自上而下、自左向右，不做多栏重排；没有 OCR；详见 [docs/pdf.md](docs/pdf.md)。
- 未实现：OCR（扫描 PDF 需先做 OCR 预处理）、多租户与鉴权、流式输出、并发压测；FAISS / Milvus 后端已作为可选依赖提供，JSON 持久化已支持，答案级评测已提供离线抽取式基线，PDF 版面解析已作为可选 `pdf` extra 提供，LLM 模式的指标需配置真实端点后自行运行。

## Roadmap

- [x] 接入 BGE embedding 与 bge-reranker，在现有评测集上完成 A/B 对比（v0.2.0）
- [x] FAISS 索引适配（可选依赖，v0.3.0）
- [x] 答案级评测：引用正确率、拒答率、忠实度（v0.4.0）
- [x] Milvus 索引适配、Docker Compose 示例与 JSON 持久化（v0.5.0）
- [x] PDF 版面解析接入，将图表单独归档为可检索单元，引用支持页码与 bbox（v0.6.0）

## License

[MIT](LICENSE) © 2026 Chenglin Du
