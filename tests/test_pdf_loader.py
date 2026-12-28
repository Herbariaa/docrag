"""Tests for the optional PDF layout loader, chunking, citations and eval suite.

PyMuPDF is optional: when it is not installed this module is skipped via
``pytest.importorskip`` and the default Markdown/TXT paths keep running.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip(
    "pymupdf", reason='optional PyMuPDF extra is not installed (pip install -e ".[pdf]")'
)

from fastapi.testclient import TestClient  # noqa: E402

from docrag.api import create_app  # noqa: E402
from docrag.chunking import chunk_document  # noqa: E402
from docrag.loaders import load_corpus  # noqa: E402
from docrag.pdf_demo import PDF_DOC_ID, PDF_TITLE, build_demo_pdf  # noqa: E402
from docrag.pdf_evaluation import (  # noqa: E402
    evaluate_pdf_retrieval,
    label_matches,
    load_pdf_eval_set,
)
from docrag.pdf_loader import load_pdf, rows_to_markdown  # noqa: E402
from docrag.pipeline import RagPipeline  # noqa: E402
from docrag.types import Citation, SearchHit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMO_PDF = ROOT / "data" / "pdf_corpus" / "fund_report.pdf"
DEMO_EVAL = ROOT / "data" / "pdf_eval_set.jsonl"


@pytest.fixture(scope="module")
def built_pdf(tmp_path_factory) -> Path:
    return build_demo_pdf(tmp_path_factory.mktemp("pdf_demo") / "fund_report.pdf")


@pytest.fixture(scope="module")
def layout_doc(built_pdf: Path, tmp_path_factory):
    figure_dir = tmp_path_factory.mktemp("pdf_figures")
    return load_pdf(
        built_pdf,
        doc_id=PDF_DOC_ID,
        title=PDF_TITLE,
        extract_figures_dir=figure_dir,
    )


@pytest.fixture(scope="module")
def blocks(layout_doc) -> list[dict]:
    return layout_doc.metadata["layout_blocks"]


@pytest.fixture(scope="module")
def chunks(layout_doc):
    return chunk_document(layout_doc)


@pytest.fixture(scope="module")
def demo_pipeline():
    pipeline = RagPipeline()
    pipeline.index(load_corpus(ROOT / "data" / "pdf_corpus"))
    return pipeline


# --------------------------------------------------------------------------- loader


def test_loader_preserves_pages_bbox_and_reading_order(layout_doc, blocks) -> None:
    assert layout_doc.doc_id == PDF_DOC_ID
    assert layout_doc.title == PDF_TITLE
    assert layout_doc.metadata["format"] == "pdf"
    assert layout_doc.metadata["pages"] == 3
    assert layout_doc.metadata["empty_pages"] == []

    pages = [block["page"] for block in blocks]
    assert sorted(pages) == pages, "blocks must be in page order"
    assert set(pages) == {1, 2, 3}
    assert len({block["block_id"] for block in blocks}) == len(blocks)

    for block in blocks:
        x0, y0, x1, y1 = block["bbox"]
        assert 1 <= block["page"] <= 3
        assert 0 <= x0 < x1 <= 595.5
        assert 0 <= y0 < y1 <= 842.5

    # Within a page the blocks are ordered top-to-bottom by bbox.
    for page in (1, 2, 3):
        tops = [block["bbox"][1] for block in blocks if block["page"] == page]
        assert tops == sorted(tops)


def test_loader_parses_heading_hierarchy_and_text_types(layout_doc, blocks) -> None:
    headings = [block for block in blocks if block["type"] == "heading"]
    assert [block["text"] for block in headings] == [
        PDF_TITLE,
        "一、基金概况",
        "二、业绩表现与图表说明",
        "三、风险提示与指标",
    ]
    assert headings[0]["level"] == 1
    assert all(block["level"] == 2 for block in headings[1:])
    assert [block["page"] for block in headings] == [1, 1, 2, 3]

    lists = [block for block in blocks if block["type"] == "list"]
    assert [(block["page"], len(block["text"].splitlines())) for block in lists] == [
        (1, 3),
        (3, 3),
    ]
    assert "基金托管人：星海银行股份有限公司" in lists[0]["text"]
    assert "市场风险" in lists[1]["text"]

    paragraphs = [block for block in blocks if block["type"] == "paragraph"]
    texts = "\n".join(block["text"] for block in paragraphs)
    assert "星河稳健成长基金成立于 2021 年 3 月 15 日" in texts
    assert "自上而下的资产配置" in texts
    assert "2023 年三季度出现阶段性回撤" in texts
    assert "夏普比率连续两年提高" in texts
    # The synthetic note must not leak into a heading.
    assert all("合成示例" not in block["text"] for block in headings)


def test_loader_extracts_tables_with_caption_and_rows(blocks) -> None:
    tables = [block for block in blocks if block["type"] == "table"]
    assert len(tables) == 2

    first, second = tables
    assert first["page"] == 1 and second["page"] == 3
    assert first["caption"] == "表 1 基金基本要素"
    assert second["caption"] == "表 2 近三年风险与收益指标"
    assert first["caption_bbox"][3] <= first["bbox"][1] + 1.0  # caption above table
    assert second["caption_bbox"][3] <= second["bbox"][1] + 1.0

    assert first["table_rows"][0] == ["项目", "内容", "备注"]
    assert ["管理费率", "1.20%", "按前一日基金资产净值计提"] in first["table_rows"]
    assert ["业绩比较基准", "沪深300指数×60% + 中债综合指数×40%", "每日计算"] in first["table_rows"]
    assert first["table_markdown"].splitlines()[0] == "| 项目 | 内容 | 备注 |"
    assert "| --- | --- | --- |" in first["table_markdown"].splitlines()[1]
    assert "| 管理费率 | 1.20% | 按前一日基金资产净值计提 |" in first["table_markdown"]

    assert second["table_rows"][0] == ["指标", "2023 年", "2024 年", "2025 年"]
    assert second["table_rows"][1] == ["年度收益率", "-4.10%", "12.80%", "19.70%"]
    assert second["table_rows"][3] == ["夏普比率", "-0.32", "0.71", "1.08"]
    assert len(second["table_rows"]) == 4

    # Table text is consumed by the table unit and not duplicated as paragraphs.
    paragraph_text = "\n".join(
        block["text"] for block in blocks if block["type"] == "paragraph"
    )
    assert "1.20%" not in paragraph_text
    assert "按前一日基金资产净值计提" not in paragraph_text
    assert "| 夏普比率" not in paragraph_text and "-0.32" not in paragraph_text
    assert "表 1 基金基本要素" not in paragraph_text


def test_loader_extracts_figure_with_bbox_caption_and_image(blocks, tmp_path) -> None:
    figures = [block for block in blocks if block["type"] == "figure"]
    assert len(figures) == 1
    figure = figures[0]
    assert figure["page"] == 2
    assert figure["caption"] == "图 1 近三年基金净值走势（示意）"
    assert figure["text"] == figure["caption"]
    x0, y0, x1, y1 = figure["bbox"]
    # The unit bbox is the union of the image region and its caption so a
    # citation highlight covers both.
    assert x0 == pytest.approx(74.0, abs=2.0)
    assert y0 == pytest.approx(196.0, abs=2.0)
    assert x1 == pytest.approx(394.22, abs=2.0)
    assert y1 == pytest.approx(386.0, abs=2.0)
    caption_bbox = figure["caption_bbox"]
    assert caption_bbox[1] > y0 + 100  # caption sits below the image
    assert caption_bbox[3] == pytest.approx(y1, abs=0.01)
    image_path = Path(figure["image_path"])
    assert image_path.exists() and image_path.stat().st_size > 1_000
    assert image_path.suffix == ".png"

    section_text = "\n".join(b["text"] for b in blocks if b["page"] == 2)
    assert "具体净值走势见图 1" in section_text
    assert "图 1 显示" in section_text


def test_rows_to_markdown_escapes_pipes_and_pads_rows() -> None:
    markdown = rows_to_markdown([["a|b", "c"], ["1"], ["2", "3", "4"]])
    lines = markdown.splitlines()
    assert lines[0] == "| a\\|b | c |  |"
    assert lines[1] == "| --- | --- | --- |"
    assert lines[2] == "| 1 |  |  |"
    assert lines[3] == "| 2 | 3 | 4 |"
    assert rows_to_markdown([]) == ""


def test_load_corpus_skips_non_pdf_files_and_loads_pdf(built_pdf: Path, tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# Notes\n\nPlain markdown.\n", encoding="utf-8")
    (tmp_path / "fund_report.pdf").write_bytes(built_pdf.read_bytes())
    documents = load_corpus(tmp_path)
    by_suffix = {Path(doc.source).suffix: doc for doc in documents}
    assert set(by_suffix) == {".md", ".pdf"}
    assert "layout_blocks" in by_suffix[".pdf"].metadata
    assert "layout_blocks" not in by_suffix[".md"].metadata

    single = load_corpus(tmp_path / "fund_report.pdf")
    assert len(single) == 1 and single[0].metadata["pages"] == 3


# --------------------------------------------------------------------------- chunking


def test_chunks_carry_page_bbox_block_type_and_caption(layout_doc, chunks) -> None:
    assert chunks, "expected retrieval units"
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    for chunk in chunks:
        assert chunk.chunk_id.startswith(f"{PDF_DOC_ID}#")
        assert "layout_blocks" not in chunk.metadata
        assert chunk.metadata["pages"] == [chunk.metadata["page"]]
        assert "caption" in chunk.metadata
        assert chunk.metadata["block_ids"]
        bbox = chunk.metadata["bbox"]
        assert len(bbox) == 4 and bbox[0] < bbox[2] and bbox[1] < bbox[3]
        assert chunk.metadata["block_type"] in {"paragraph", "list", "mixed", "table", "figure"}
    assert all(chunk.heading_path != PDF_TITLE for chunk in chunks)
    assert not any(chunk.heading_path.startswith(PDF_TITLE) for chunk in chunks)


def test_table_and_figure_units_are_independent(chunks) -> None:
    tables = [chunk for chunk in chunks if chunk.metadata["block_type"] == "table"]
    figures = [chunk for chunk in chunks if chunk.metadata["block_type"] == "figure"]
    assert [chunk.metadata["page"] for chunk in tables] == [1, 3]
    assert [chunk.metadata["caption"] for chunk in tables] == [
        "表 1 基金基本要素",
        "表 2 近三年风险与收益指标",
    ]
    assert [chunk.heading_path for chunk in tables] == ["一、基金概况", "三、风险提示与指标"]

    first_table = tables[0]
    assert first_table.text.startswith("表 1 基金基本要素\n| 项目 | 内容 | 备注 |")
    assert first_table.metadata["table_rows"][2] == ["管理费率", "1.20%", "按前一日基金资产净值计提"]
    assert first_table.metadata["table_markdown"] in first_table.text
    assert first_table.metadata["caption_bbox"]

    second_table = tables[1]
    assert "| 最大回撤 | -14.20% | -9.60% | -7.30% |" in second_table.text
    assert "| 年度收益率 | -4.10% | 12.80% | 19.70% |" in second_table.text

    assert len(figures) == 1
    figure = figures[0]
    assert figure.metadata["page"] == 2
    assert figure.heading_path == "二、业绩表现与图表说明"
    assert figure.text == "图 1 近三年基金净值走势（示意）"
    assert figure.metadata["caption"] == figure.text
    assert Path(figure.metadata["image_path"]).exists()
    assert figure.metadata["bbox"][1] == pytest.approx(196.0, abs=2.0)


def test_body_chunks_reference_nearby_captions_and_text_windows(chunks, layout_doc) -> None:
    body_p2 = [c for c in chunks if c.metadata["page"] == 2 and "2023 年三季度" in c.text]
    assert len(body_p2) == 1
    assert body_p2[0].metadata["block_type"] in {"paragraph", "mixed"}
    assert "图 1 近三年基金净值走势（示意）" in body_p2[0].metadata["related_captions"]
    assert "图 1 显示" in body_p2[0].text
    assert "图 1 近三年基金净值走势（示意）" not in body_p2[0].text

    body_p1 = [c for c in chunks if c.metadata["page"] == 1 and "基金托管人" in c.text]
    assert len(body_p1) == 1
    assert body_p1[0].metadata["block_type"] in {"list", "mixed"}
    assert body_p1[0].metadata["related_captions"] == ["表 1 基金基本要素"]
    assert "表 1 基金基本要素" not in body_p1[0].text

    # All metadata must be JSON serialisable so it can travel through the API.
    for chunk in chunks:
        json.dumps(chunk.to_dict(), ensure_ascii=False)


def test_oversized_layout_blocks_are_windowed_but_tables_stay_whole(layout_doc) -> None:
    long_block = {
        "block_id": "p1-b99",
        "type": "paragraph",
        "text": "甲" * 1000,
        "page": 1,
        "bbox": [10.0, 10.0, 500.0, 40.0],
        "caption": None,
        "level": None,
        "section": "",
    }
    small = chunk_document(layout_doc, max_chars=300, overlap=30)
    assert all(
        len(chunk.text) <= 300
        for chunk in small
        if chunk.metadata["block_type"] not in {"table", "figure"}
    )

    import copy

    doc = copy.deepcopy(layout_doc)
    doc.metadata["layout_blocks"].append(long_block)
    windowed = [c for c in chunk_document(doc, max_chars=300, overlap=30) if c.metadata["page"] == 1 and c.text.startswith("甲")]
    assert len(windowed) >= 4
    assert all(c.metadata["block_type"] == "paragraph" and c.metadata["caption"] is None for c in windowed)
    assert all(c.metadata["bbox"] == [10.0, 10.0, 500.0, 40.0] for c in windowed)

    # A huge table still becomes exactly one chunk.
    table_chunk = [c for c in small if c.metadata["block_type"] == "table"][0]
    doc.metadata["layout_blocks"][[i for i, b in enumerate(doc.metadata["layout_blocks"]) if b["type"] == "table"][0]]["table_markdown"] = "| x |\n" + ("| " + "乙" * 200 + " |\n") * 5
    table_chunks = [c for c in chunk_document(doc, max_chars=100) if c.metadata["block_type"] == "table"]
    assert len(table_chunks) == 2


# --------------------------------------------------------------------------- citations / API / CLI


def test_citation_defaults_keep_backward_compatible_constructor() -> None:
    citation = Citation(
        index=1,
        chunk_id="risk#000",
        doc_id="risk",
        title="风险指标",
        heading_path="最大回撤",
        score=0.5,
        text="最大回撤衡量净值从历史高点到随后低点的最大跌幅。",
    )
    assert citation.page is None and citation.bbox is None
    assert citation.block_type is None and citation.caption is None
    payload = citation.to_dict()
    assert payload["page"] is None and payload["bbox"] is None
    assert payload["caption"] is None and payload["block_type"] is None
    assert payload["text"] == "最大回撤衡量净值从历史高点到随后低点的最大跌幅。"


def test_pipeline_citations_include_page_and_bbox_for_table_and_figure(demo_pipeline) -> None:
    answer = demo_pipeline.answer("业绩比较基准是什么？", top_k=3, use_llm=False)
    citations = answer.citations
    assert citations
    table_citation = citations[0]
    assert table_citation.page == 1
    assert table_citation.block_type == "table"
    assert table_citation.caption == "表 1 基金基本要素"
    assert table_citation.bbox is not None and len(table_citation.bbox) == 4
    assert "沪深300指数×60% + 中债综合指数×40%" in table_citation.text

    # The LLM context carries the page marker so generated answers can point
    # back to the PDF page as well.
    class _CapturingLLM:
        user_prompt = ""

        def generate(self, *, system: str, user: str) -> str:
            self.user_prompt = user
            return "业绩比较基准为沪深300×60%+中债综合×40% [1]"

    fake = _CapturingLLM()
    demo_pipeline.llm = fake
    try:
        llm_answer = demo_pipeline.answer("业绩比较基准是什么？", top_k=1, use_llm=True)
    finally:
        demo_pipeline.llm = None
    assert llm_answer.mode == "llm"
    assert "(第1页)" in fake.user_prompt
    assert "表 1 基金基本要素" in fake.user_prompt
    assert llm_answer.citations[0].page == 1

    figure_answer = demo_pipeline.answer("近三年基金净值走势图说明了什么？", top_k=3, use_llm=False)
    figure_citations = [
        citation for citation in figure_answer.citations if citation.block_type == "figure"
    ]
    assert figure_citations, [c.to_dict() for c in figure_answer.citations]
    assert figure_citations[0].page == 2
    assert figure_citations[0].caption == "图 1 近三年基金净值走势（示意）"
    assert figure_citations[0].bbox is not None


def test_api_qa_exposes_page_and_bbox(layout_doc) -> None:
    client = TestClient(create_app(RagPipeline()))
    ingest = client.post(
        "/v1/documents",
        json={
            "documents": [
                {
                    "doc_id": layout_doc.doc_id,
                    "title": layout_doc.title,
                    "text": layout_doc.text,
                    "source": layout_doc.source,
                    "metadata": layout_doc.metadata,
                }
            ]
        },
    )
    assert ingest.status_code == 200
    assert ingest.json()["documents"] == 1

    search = client.post("/v1/search", json={"query": "表 2 夏普比率", "top_k": 5})
    assert search.status_code == 200
    hits = search.json()["hits"]
    table_hits = [hit for hit in hits if hit["metadata"]["block_type"] == "table"]
    assert table_hits
    assert table_hits[0]["metadata"]["page"] == 3
    assert len(table_hits[0]["metadata"]["bbox"]) == 4

    qa = client.post(
        "/v1/qa", json={"query": "业绩比较基准是什么？", "top_k": 3, "use_llm": False}
    )
    assert qa.status_code == 200
    payload = qa.json()
    assert payload["mode"] == "extractive"
    top = payload["citations"][0]
    assert top["page"] == 1
    assert top["block_type"] == "table"
    assert top["caption"] == "表 1 基金基本要素"
    assert len(top["bbox"]) == 4


def test_cli_ask_and_eval_pdf(built_pdf, capsys, tmp_path) -> None:
    from docrag.__main__ import main

    corpus = ROOT / "data" / "pdf_corpus"
    assert DEMO_PDF.exists(), "run python scripts/build_pdf_demo.py"
    assert built_pdf.stat().st_size > 5_000

    rc = main(["ask", "--corpus", str(corpus), "基金的管理费率是多少？"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "p.1" in out and "bbox=" in out

    json_rc = main(["ask", "--corpus", str(corpus), "--json", "夏普比率"])
    assert json_rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(c.get("block_type") == "table" and c.get("page") == 3 for c in payload["citations"])

    output = tmp_path / "pdf_eval.json"
    eval_rc = main(["eval-pdf", "--corpus", str(corpus), "--eval-set", str(DEMO_EVAL), "--output", str(output)])
    assert eval_rc == 0
    capsys.readouterr()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["queries"] == 10
    assert report["config"]["corpus"] == str(corpus)
    assert "hybrid+rerank" in report["results"]


# --------------------------------------------------------------------------- evaluation


def test_pdf_eval_set_is_well_formed() -> None:
    samples = load_pdf_eval_set(DEMO_EVAL)
    assert len(samples) == 10
    assert all(sample.relevant for sample in samples)
    types = {label["block_type"] for sample in samples for label in sample.relevant}
    assert {"table", "figure", "paragraph", "list"} <= types


def test_label_matching_requires_location(demo_pipeline) -> None:
    chunk = [c for c in demo_pipeline.chunks if c.metadata["block_type"] == "table"][0]
    hit = SearchHit(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=chunk.title,
        heading_path=chunk.heading_path,
        text=chunk.text,
        score=1.0,
        source=chunk.source,
        metadata=chunk.metadata,
    )
    assert label_matches(hit, {"doc_id": PDF_DOC_ID, "page": 1, "block_type": "table", "caption_contains": "表 1"})
    assert not label_matches(hit, {"doc_id": PDF_DOC_ID, "page": 2, "block_type": "table"})
    assert not label_matches(hit, {"doc_id": PDF_DOC_ID, "block_type": "figure"})


@pytest.mark.parametrize(
    "label",
    [
        {"doc_id": PDF_DOC_ID, "page": 1, "block_type": "table", "caption_contains": "表 1"},
        {"doc_id": PDF_DOC_ID, "page": 2, "block_type": "figure", "caption_contains": "图 1"},
        {"doc_id": PDF_DOC_ID, "page": 3, "block_type": "table", "caption_contains": "表 2"},
    ],
)
def test_each_table_and_figure_unit_is_retrievable_by_type_and_page(demo_pipeline, label) -> None:
    hits = demo_pipeline.search(f"{label.get('caption_contains', '')} {label['block_type']}", top_k=10, mode="bm25", rerank=False)
    assert any(label_matches(hit, label) for hit in hits)
    matched = next(hit for hit in hits if label_matches(hit, label))
    assert matched.metadata["bbox"] is not None
    assert matched.metadata["page"] == label["page"]


def test_pdf_retrieval_metrics_on_synthetic_report(demo_pipeline) -> None:
    samples = load_pdf_eval_set(DEMO_EVAL)
    report = evaluate_pdf_retrieval(demo_pipeline, samples, ks=(1, 3, 5))
    assert report["queries"] == 10
    assert set(report["results"]) == {"bm25", "vector", "hybrid", "hybrid+rerank"}
    for mode, metrics in report["results"].items():
        assert 0.0 <= metrics["recall@1"] <= 1.0
        assert 0.0 <= metrics["mrr"] <= 1.0
        assert 0.0 <= metrics["bbox_coverage@3"] <= 1.0
        assert metrics["avg_latency_ms"] >= 0.0
    best = report["results"]["hybrid+rerank"]
    # Baseline numbers on the 10-query synthetic set; every labelled table /
    # figure / paragraph / list unit must be found within the top 3.
    assert best["recall@1"] >= 0.7
    assert best["recall@3"] == 1.0
    assert best["mrr"] >= 0.85
    assert best["page_accuracy@1"] == 1.0
    assert best["block_type_accuracy@1"] >= 0.7
    assert best["bbox_coverage@1"] == 1.0
    assert "avg_latency_ms" in best
    json.dumps(report, ensure_ascii=False)


def test_demo_pdf_matches_committed_fixture(layout_doc) -> None:
    committed = load_pdf(DEMO_PDF, doc_id=PDF_DOC_ID, title=PDF_TITLE)
    assert committed.text == layout_doc.text
    assert committed.metadata["pages"] == 3
    committed_types = [b["type"] for b in committed.metadata["layout_blocks"]]
    assert committed_types == [b["type"] for b in layout_doc.metadata["layout_blocks"]]
