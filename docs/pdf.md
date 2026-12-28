# PDF 版面解析、表格/图表独立检索与引用定位（v0.6.0）

本版为 docrag 增加了**可选**的 PDF 版面解析链路：PDF 页面被解析为带页码、坐标和阅读顺序的版面块，表格与图（含题注）成为可被单独检索、单独引用的单元，引用可以定位回 PDF 的页码与 bbox 区域。整条链路完全离线，不需要 LLM 或网络，默认安装（未安装 `pdf` extra）时行为与之前完全一致。

## 安装

```bash
pip install -e ".[pdf]"          # PyMuPDF>=1.24，唯一新增的可选依赖
# 或在已有 .venv 中：
.venv/bin/pip install -e ".[pdf]"
```

- 未安装 PyMuPDF 时，Markdown / TXT / JSONL 的加载、分块、检索、问答、API 与全部既有测试不受影响。
- 此时 `load_pdf()` 以及目录中出现的 `.pdf` 文件会抛出 `docrag.pdf_loader.PDFDependencyError`（`ImportError` 子类），错误信息包含安装命令。
- `tests/test_pdf_optional.py` 通过在子进程中屏蔽 `pymupdf` / `fitz` 导入来验证上述行为；`tests/test_pdf_loader.py` 在缺少 PyMuPDF 时自动 `importorskip` 跳过。

## 快速开始

```bash
# 1) 生成合成示例 PDF（3 页：标题层级、段落、列表、2 张表、1 张图 + 题注）
.venv/bin/python scripts/build_pdf_demo.py

# 2) 离线问答：引用行会带上页码与 bbox
docrag ask --corpus data/pdf_corpus "业绩比较基准是什么？"
# 根据资料：| 业绩比较基准 | 沪深300指数×60% + 中债综合指数×40% | 每日计算 | [1]
# [1] 星河稳健成长基金年度报告 · 一、基金概况 (fund_report#004) · p.1 bbox=60.0,333.9,530.0,453.9

docrag ask --corpus data/pdf_corpus "近三年基金净值走势图说明了什么？"

# 3) PDF 版面/图表检索评测，并写出 JSON 报告
docrag eval-pdf --corpus data/pdf_corpus --eval-set data/pdf_eval_set.jsonl \
  --output eval/results_pdf.json
```

`ask` 的其余参数（`--json`、`--reranker bge` 等）同样适用于 PDF 语料。`eval-pdf` 支持 `--embedder`、`--reranker`、`--device`、`--index-backend`、`--milvus-*`、`--save-index`。

Python 侧：

```python
from docrag.loaders import load_corpus
from docrag.pipeline import RagPipeline

pipeline = RagPipeline()
pipeline.index(load_corpus("data/pdf_corpus"))   # .pdf 自动走 load_pdf
answer = pipeline.answer("2024 年最大回撤是多少", top_k=3, use_llm=False)
for c in answer.citations:
    print(c.chunk_id, c.block_type, c.page, c.bbox, c.caption)
    # fund_report#011 table 3 [60.0, 239.38, 530.0, 335.38] 表 2 近三年风险与收益指标
```

## 实现了什么

### 1. 可选 PDF 加载器（`docrag/pdf_loader.py`）

`load_pdf(path, *, doc_id=None, title=None, extract_figures_dir=None, extract_dpi=110, min_figure_size=24.0) -> Document`

- 逐页提取文本块、表格（PyMuPDF `page.find_tables()`）与栅格图片，合并被 PDF 换行拆开的段落续行（同一列、行距紧凑、字号一致），列表项保持为带项目符号的独立行。
- 每个版面块带有：`type`（`heading` / `paragraph` / `list` / `table` / `figure`）、`text`、**1 起始页码 `page`**、**PDF 点坐标 `bbox = [x0, y0, x1, y1]`**（左上原点）、所属章节 `section`；标题带 `level`，表格带 `table_markdown` / `table_rows`，表格/图带 `caption` 与 `caption_bbox`，图带 `image_path` 与 `caption_only`。
- 完整版面块列表按阅读顺序保存在 `Document.metadata["layout_blocks"]`；`Document.metadata` 另含 `filename`、`format="pdf"`、`pages`（页数）、`empty_pages`。
- `extract_figures_dir=...` 时把每个带题注的图片区域连同题注渲染为 PNG，路径写入该单元的 `metadata["image_path"]`；默认不落盘。
- `load_corpus()` 对 `.pdf` 自动委派给 `load_pdf()`，目录内可混合 md/txt/jsonl/pdf。

### 2. 结构解析与阅读顺序

- **标题层级**：优先使用 PDF 书签大纲（`doc.get_toc()`）的层级；没有大纲时，把识别为标题的字号从大到小映射为 level 1..6。标题判定：字号 ≥ 正文 × 1.12 且 ≥ 正文 + 1pt，或在大纲中，且文本 ≤ 120 字、≤ 3 行。
- **段落 / 列表**：普通文本块为 `paragraph`；所有非空行均以项目符号（`•`、`-`、`·`、`◦`、`▪`、`1.`、`1、`、`(1)`、`（1）` 等）开头的块为 `list`。
- **表格**：只有**有框线（ruled grid）**且能被 `find_tables()` 识别的表格才会被抽取；输出 `table_rows`（二维字符串数组，JSON 行单元）与 `table_markdown`（GFM 管道表）。表格文本不再重复进入正文段落。
- **图表题注关联**：一个短小、独立成块、以 `表 N` / `图 N`（或 `Table N` / `Figure N`）开头且不含句末标点/逗号的文本被判定为题注。表格取**上方最近**的题注，图片取**下方最近**的题注；题注从正文中移除并挂到对应单元。正文中诸如「图 1 显示，……。」「表 2 中，……」这样的引用句不会被误判为题注。
- **图单元**：带题注的栅格图片归档为 `figure`，`bbox` 为图片与题注区域的并集；没有栅格图片但存在 `图 N` 题注（例如纯矢量绘制的图表）时，仍以题注为文本归档一个 `figure` 单元（`caption_only=True`，`bbox` 为题注位置，`image_path=None`）。**没有题注的图片不建立图单元**。
- **阅读顺序**：按页内文本块/表格/图片的纵向位置、再横向位置排序（top-to-bottom, left-to-right），块内行序来自 PyMuPDF。页码即 PDF 物理页顺序。

### 3. 分块：表格/图/列表成为独立检索单元（`docrag/chunking.py`）

当 `Document` 带 `layout_blocks` 时，`chunk_document()` 走版面分块路径（原有 Markdown 标题分块路径不变，且不带 `page`/`bbox` 的元数据保持为空/不出现）：

| 版面块 | 分块行为 | chunk `metadata["block_type"]` |
| --- | --- | --- |
| heading | 不作为独立 chunk；其文本进入 `heading_path`（用 ` > ` 连接，首段与文档标题相同时省略） | — |
| paragraph | 每个段落一个 chunk（超过 `max_chars` 时按句子边界滑窗切分，各窗口沿用该块的 `page`/`bbox`） | `paragraph` |
| list（连续） | 同一标题下相邻列表块按字符预算合并，保留换行；与其他类型不混合 | `list` |
| table | **永远单独成块**，不与正文合并；文本 = `题注 + 换行 + 表格 Markdown`（无题注时仅 Markdown） | `table` |
| figure | **永远单独成块**，文本 = 题注 | `figure` |

每个 chunk 的 `metadata`：

- `page`: int，1 起始页码
- `bbox`: `[x0, y0, x1, y1]`（PDF 点）
- `block_type`: `paragraph` / `list` / `table` / `figure`（仅版面分块）
- `caption`: 表格/图的题注，其他为 `None`
- 表格：`table_markdown`、`table_rows`（行单元，可 GET 后自行序列化为 JSON/CSV）、`caption_bbox`
- 图：`caption_bbox`、`image_path`（若渲染）、`caption_only`（若仅有题注）
- 正文段落/列表 chunk 带 `related_captions`：同一标题章节内所有带题注的表/图题注列表，把正文与该章节的图表关联起来；表格/图 chunk 本身不带该键。
- chunk id 形如 `fund_report#004`，表格 `text` 为题注 + Markdown、图 `text` 为题注，可直接被 BM25/向量/混合检索命中。

### 4. 引用回链：页码 + bbox（`Citation` / API / CLI）

`Citation` 新增四个带默认值的可选字段，旧构造方式 `Citation(index, chunk_id, doc_id, title, heading_path, score, text)` 与旧 `to_dict()` 键完全兼容：

- `page: int | None`
- `bbox: list[float] | None`
- `block_type: str | None`
- `caption: str | None`

- `RagPipeline._citations()` 从命中 chunk 的 metadata 填充上述字段；非 PDF 来源保持 `None`。
- LLM 模式的上下文中给每条资料加上 `(第N页)` 标记，提示模型在回答里引用编号。
- `/v1/search` 返回的 `SearchHit.metadata`、`/v1/qa` 返回的 `citations[*].{page,bbox,block_type,caption}` 均含定位信息。
- CLI `docrag ask` 的引用行末尾输出 `· p.1 bbox=60.0,333.9,530.0,453.9`；`--json` 输出完整字段。

前端可用 `bbox / [page_width, page_height]`（或 PDF.js `viewport.convertToViewportRectangle`）在原页上绘制高亮框。

### 5. 评测集、指标与回归测试

- `data/pdf_corpus/fund_report.pdf`：程序合成（PyMuPDF 写入）的 3 页虚拟基金年报，18.4 KB，含 2 张带题注的表格（中文/数字单元格）、1 张带题注的示意图、标题层级、段落与列表。**完全虚构**（基金代码 XE2021001 等均为占位），生成脚本 `scripts/build_pdf_demo.py` / `docrag/pdf_demo.py` 可复现。
- `data/pdf_eval_set.jsonl`：10 条查询，标签含 `doc_id`、`page`、`block_type`、`caption_contains` / `text_contains` / `section_contains`，覆盖表格 4 条、图 1 条、列表 2 条、段落 3 条，分布于 3 页。
- `docrag/pdf_evaluation.py`：`load_pdf_eval_set`、`evaluate_pdf_retrieval(pipeline, samples, modes=(...), ks=(1,3,5))`，对每条查询在指定模式上检索并计算：
  - `recall@K`：top-K 中是否存在满足该查询**任一完整标签**的命中（查询级）
  - `label_recall@K`：所有标签被命中的比例（标签级）
  - `mrr`：第一个相关命中的倒数排名
  - `page_accuracy@1`：top-1 命中的 `page` 是否等于该查询标签页码（只看页码，不要求单元类型正确）
  - `block_type_accuracy@1`：top-1 命中的 `block_type` 是否等于标签类型
  - `bbox_coverage@K`：top-K 命中中带合法 `page`+`bbox` 的比例
  - `avg_latency_ms`
- `tests/test_pdf_loader.py`（21 个用例）：页码/bbox/顺序、标题层级、段落/列表、两张表的 Markdown/JSON 行、题注不误判、图单元与正文关联、HTML/Markdown 表格单元、chunk 独立性与元数据、Citation 旧构造兼容、管线引用含页码+bbox、LLM 上下文带页码标记、API 写入/检索/问答、CLI ask/--json/eval-pdf、评测集格式、标签匹配、各单元可检索、指标阈值、PDF demo 与提交的语料一致。
- 默认测试集仍可在**不安装** PyMuPDF 的环境运行。

## 评测结果（离线基线，合成 3 页语料，10 条查询）

`eval/results_pdf.json` 由上面命令生成；检索器为默认 `HashingEmbedder`（2048 维）+ `LexicalReranker`。

| 模式 | Recall@1 | Recall@3 | MRR | Page Acc@1 | BlockType Acc@1 | bbox Cov@1 | bbox Cov@3 | 平均耗时 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.70 | 1.00 | 0.85 | 1.00 | 0.70 | 1.00 | 1.00 | 0.018 |
| vector | 0.70 | 1.00 | 0.85 | 1.00 | 0.70 | 1.00 | 1.00 | 0.026 |
| hybrid | 0.70 | 1.00 | 0.85 | 1.00 | 0.70 | 1.00 | 1.00 | 0.043 |
| hybrid+rerank | 0.70 | 1.00 | 0.85 | 1.00 | 0.70 | 1.00 | 1.00 | 0.286 |

- 所有 10 条查询的正确单元都在 top-3（Recall@3 = 1.0、label recall@3 = 1.0），所有返回命中都带合法页码与 bbox（覆盖率 100%），top-1 命中页码全部正确。
- 三条查询（「管理费率是多少」「2023 年年度收益率」「夏普比率如何变化」）的 top-1 是**同页同章节的正文段落**：该段落概述了同一主题（如「管理费率和托管费率按日计提」），而确切数值在表格里，表格排在第 2 位。这是词面/哈希向量基线的真实局限，未针对评测集调参；图与表各自排名第一的查询（业绩比较基准→表 1、近三年基金净值走势→图 1、2024 年最大回撤→表 2）证明 `table` / `figure` 单元可被单独检索并返回 `page + bbox + caption`。
- 该数字只反映合成小样本上的回归基线，不代表真实复杂 PDF 的精度。

## 精度限制与 OCR 边界

**没有 OCR。** 扫描件或纯图片页（无文本层）不会被识别为文字、表格或题注，加载结果为空/仅有少量内容；请先做 OCR 预处理（如 `ocrmypdf input.pdf output.pdf`，或商业/开源版面 OCR 工具），再把带文本层的 PDF 交给 docrag。OCR 后的字符错误、坐标偏移由 OCR 工具负责。

其他已知边界：

- **版面模型是启发式基线，不是深度学习版面分析模型**：阅读顺序按块 bbox 自上而下、自左向右排序，**不做多栏重排**；双栏/多栏、报刊、复杂杂志页面可能交错。需要更强版面恢复时可把 `layout_blocks` 替换为外部版面模型（如 PaddleOCR Layout / MinerU / Docling）的输出。
- **表格仅限有框线网格**：无框线表格、合并单元格、跨页表格、嵌套表格可能漏检或行列错位；PyMuPDF 版本差异也会影响 `find_tables()` 结果（`pyproject.toml` 要求 `PyMuPDF>=1.24`，本次验证环境实测 `pymupdf 2.3`）。单元格内的多行文本会按行合并为单格。
- **标题/列表/题注依赖启发式**：字号阈值、书签、`表 N`/`图 N` 模式在规范排版的报告中有效；无书签且字号不区分的 PDF 可能层级扁平或误判；非「表/图 + 编号」格式的题注不会被识别；无题注的图片不会建立图单元；矢量图表只能归档题注（`caption_only=True`），bbox 仅覆盖题注，不含图形区域；相邻块被合并时 `bbox` 取同页块的并集。
- **bbox 是 PDF 点坐标（1/72 英寸）**，旋转页/裁剪框（CropBox）未做额外变换；旋转、非零 CropBox 的 PDF 高亮前需按查看器的变换换算。
- **加密 PDF**（需要密码）会抛出 `ValueError`；损坏或非 PDF 文件由 PyMuPDF 报错。
- **段落续行合并**依赖同一列、紧凑行距与相同字号；多栏混排、首行缩进较大或字号不一的段落可能被拆成多个 chunk，或因同一块内行距被误并。
- 列表要求每一行都以项目符号开头；列表项换行后无符号的续行会被并入同一列表项但保留换行；列表内部空行使行距变大时仍按列表处理。
- 页码指 PDF 物理页（第 1 页 = 第一页），不解析印刷页码；`page` 从 1 开始。
- 评测集的「相关」由人工标签定义，统计粒度为 chunk；标题块本身不作为可检索单元（其文本并入 `heading_path`）。
- 仅支持 `.pdf` 文本层为机器可读的中文/英文；字体缺少 ToUnicode 映射时抽取会出现乱码（PyMuPDF 限制）。

## 回归与验证命令

```bash
.venv/bin/python scripts/build_pdf_demo.py        # 重建合成 PDF
.venv/bin/python -m pytest tests/test_pdf_optional.py tests/test_pdf_loader.py
.venv/bin/python -m pytest                       # 全量：54 passed, 1 skipped（skipped 为未安装 faiss）
.venv/bin/python -m docrag eval-pdf --corpus data/pdf_corpus --eval-set data/pdf_eval_set.jsonl --output eval/results_pdf.json
```
