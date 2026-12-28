"""Programmatically build the synthetic PDF used by the PDF demo and tests.

Everything here is generated with PyMuPDF — the fund report, its numbers and
its chart are invented for testing and do not come from any real institution.
Run ``python scripts/build_pdf_demo.py`` to regenerate
``data/pdf_corpus/fund_report.pdf``.
"""

from __future__ import annotations

from pathlib import Path

PDF_FILENAME = "fund_report.pdf"
PDF_DOC_ID = "fund_report"
PDF_TITLE = "星河稳健成长基金年度报告"

_CJK_FONT = "china-s"
_LEFT = 60.0
_TEXT_WIDTH = 470.0


def _wrap(fitz, text: str, fontname: str, fontsize: float, width: float) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        candidate = current + char
        if not current or fitz.get_text_length(candidate, fontname=fontname, fontsize=fontsize) <= width:
            current = candidate
        else:
            lines.append(current)
            current = char
    if current:
        lines.append(current)
    return lines


def _draw_paragraph(
    fitz, page, text: str, *, top: float, size: float = 10.5, width: float = _TEXT_WIDTH
) -> float:
    """Draw a wrapped paragraph starting at baseline ``top``; return next baseline."""
    line_height = size * 1.55
    y = top
    for line in _wrap(fitz, text, _CJK_FONT, size, width):
        page.insert_text((_LEFT, y), line, fontname=_CJK_FONT, fontsize=size)
        y += line_height
    return y


def _draw_lines(fitz, page, lines: list[str], *, top: float, size: float = 10.5) -> float:
    line_height = size * 1.55
    y = top
    for line in lines:
        page.insert_text((_LEFT, y), line, fontname=_CJK_FONT, fontsize=size)
        y += line_height
    return y


def _draw_table(
    fitz,
    page,
    rows: list[list[str]],
    *,
    top: float,
    col_widths: list[float],
    row_height: float = 24.0,
    fontsize: float = 9.0,
) -> float:
    """Draw a ruled grid table so ``page.find_tables()`` can recover it."""
    x_edges = [_LEFT]
    for width in col_widths:
        x_edges.append(x_edges[-1] + width)
    total_width = x_edges[-1] - _LEFT
    bottom = top + row_height * len(rows)
    # Horizontal rules.
    for row in range(len(rows) + 1):
        y = top + row * row_height
        page.draw_line((_LEFT, y), (_LEFT + total_width, y), color=(0, 0, 0), width=0.6)
    # Vertical rules.
    for x in x_edges:
        page.draw_line((x, top), (x, bottom), color=(0, 0, 0), width=0.6)
    for row_index, row in enumerate(rows):
        for col_index, cell in enumerate(row):
            baseline = top + row_index * row_height + row_height / 2 + fontsize * 0.35
            # Shrink the cell font when needed so text never bleeds into the
            # neighbouring column (which would garble the extracted cell).
            inner_width = col_widths[col_index] - 8
            cell_size = fontsize
            while cell_size > 6.0 and (
                fitz.get_text_length(cell, fontname=_CJK_FONT, fontsize=cell_size)
                > inner_width
            ):
                cell_size -= 0.5
            page.insert_text(
                (x_edges[col_index] + 4, baseline),
                cell,
                fontname=_CJK_FONT,
                fontsize=cell_size,
            )
    return bottom


def _draw_chart(fitz, page, rect, points: list[tuple[float, float]]) -> None:
    """Insert a light background image and draw a polyline chart on top of it."""
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 320, 180), False)
    pix.clear_with(0xEDF3FA)
    page.insert_image(rect, pixmap=pix)
    x0, y0, x1, y1 = rect
    # Axes.
    page.draw_line((x0 + 14, y0 + 12), (x0 + 14, y1 - 14), color=(0.45, 0.5, 0.55), width=1.0)
    page.draw_line((x0 + 14, y1 - 14), (x1 - 14, y1 - 14), color=(0.45, 0.5, 0.55), width=1.0)
    page.draw_polyline(points, color=(0.12, 0.35, 0.65), width=2.4)
    for point in points:
        page.draw_circle(point, 3.0, color=(0.12, 0.35, 0.65), fill=(0.12, 0.35, 0.65))


def build_demo_pdf(path: str | Path) -> Path:
    """Write a 3-page synthetic fund report with a table and a captioned chart."""
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]  # PyMuPDF >= 1.24
    except ImportError:  # pragma: no cover - older PyMuPDF releases only ship ``fitz``
        try:
            import fitz  # type: ignore[import-not-found,no-redef]
        except ImportError as exc:
            raise ImportError(
                'Building the PDF demo requires PyMuPDF. Install it with: pip install -e ".[pdf]"'
            ) from exc

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    try:
        doc.set_metadata(
            {
                "title": f"{PDF_TITLE}（合成示例）",
                "author": "docrag synthetic demo",
                "subject": "Synthetic PDF layout fixture for docrag tests",
                "creator": "docrag.pdf_demo",
                "producer": "docrag.pdf_demo",
                "creationDate": "D:20261229000000Z",
                "modDate": "D:20261229000000Z",
            }
        )

        # ------------------------------------------------------------ page 1
        page = doc.new_page(width=595, height=842)
        page.insert_text((_LEFT, 82), PDF_TITLE, fontname=_CJK_FONT, fontsize=22)
        page.insert_text(
            (_LEFT, 106),
            "本报告为 docrag 合成示例，仅用于版面解析测试，不来自任何真实机构。",
            fontname=_CJK_FONT,
            fontsize=9.5,
        )
        page.insert_text((_LEFT, 146), "一、基金概况", fontname=_CJK_FONT, fontsize=16)
        y = _draw_paragraph(
            fitz,
            page,
            "星河稳健成长基金成立于 2021 年 3 月 15 日，主要投资于境内依法发行的股票、债券和货币市场工具。",
            top=178,
        )
        y = _draw_paragraph(
            fitz,
            page,
            "基金采用自上而下的资产配置与自下而上的个股选择相结合的策略，力争在控制回撤的前提下获取长期稳健回报。",
            top=y + 4,
        )
        y = _draw_lines(
            fitz,
            page,
            [
                "• 基金托管人：星海银行股份有限公司",
                "• 基金经理：林知远",
                "• 风险等级：R3 中风险",
            ],
            top=y + 6,
        )
        caption_y = y + 22
        page.insert_text((_LEFT, caption_y), "表 1 基金基本要素", fontname=_CJK_FONT, fontsize=10)
        _draw_table(
            fitz,
            page,
            [
                ["项目", "内容", "备注"],
                ["基金代码", "XE2021001", "深交所 / 场外"],
                ["管理费率", "1.20%", "按前一日基金资产净值计提"],
                ["托管费率", "0.20%", "按前一日基金资产净值计提"],
                ["业绩比较基准", "沪深300指数×60% + 中债综合指数×40%", "每日计算"],
            ],
            top=caption_y + 10,
            col_widths=[110, 190, 170],
        )
        y_after_table = caption_y + 10 + 24 * 5
        _draw_paragraph(
            fitz,
            page,
            "表 1 列示了基金的核心合同要素，其中管理费率和托管费率按日计提、按月支付。",
            top=y_after_table + 26,
        )

        # ------------------------------------------------------------ page 2
        page = doc.new_page(width=595, height=842)
        page.insert_text((_LEFT, 82), "二、业绩表现与图表说明", fontname=_CJK_FONT, fontsize=16)
        y = _draw_paragraph(
            fitz,
            page,
            "截至报告期末，基金近三年累计收益率为 28.40%，年化收益率为 8.65%，最大回撤为 -14.20%。具体净值走势见图 1，风险指标见表 2。",
            top=118,
        )
        chart_rect = fitz.Rect(84, 196, 420, 356)
        _draw_chart(
            fitz,
            page,
            chart_rect,
            [
                (98, 336),
                (150, 322),
                (200, 330),
                (248, 286),
                (296, 258),
                (342, 268),
                (406, 222),
            ],
        )
        page.insert_text(
            (_LEFT + 14, 384), "图 1 近三年基金净值走势（示意）", fontname=_CJK_FONT, fontsize=10
        )
        _draw_paragraph(
            fitz,
            page,
            "图 1 显示，基金净值在 2023 年三季度出现阶段性回撤，随后逐步修复并在 2025 年末创新高。",
            top=420,
        )

        # ------------------------------------------------------------ page 3
        page = doc.new_page(width=595, height=842)
        page.insert_text((_LEFT, 82), "三、风险提示与指标", fontname=_CJK_FONT, fontsize=16)
        y = _draw_paragraph(
            fitz,
            page,
            "基金过往业绩不代表未来表现，投资者应充分了解产品的风险收益特征，并根据自身风险承受能力审慎决策。",
            top=118,
        )
        y = _draw_lines(
            fitz,
            page,
            [
                "1. 市场风险：权益资产价格波动可能导致基金净值下跌。",
                "2. 信用风险：债券发行人违约可能导致组合损失。",
                "3. 流动性风险：大额赎回可能影响组合的变现能力。",
            ],
            top=y + 6,
        )
        caption_y = y + 24
        page.insert_text(
            (_LEFT, caption_y), "表 2 近三年风险与收益指标", fontname=_CJK_FONT, fontsize=10
        )
        _draw_table(
            fitz,
            page,
            [
                ["指标", "2023 年", "2024 年", "2025 年"],
                ["年度收益率", "-4.10%", "12.80%", "19.70%"],
                ["最大回撤", "-14.20%", "-9.60%", "-7.30%"],
                ["夏普比率", "-0.32", "0.71", "1.08"],
            ],
            top=caption_y + 10,
            col_widths=[140, 110, 110, 110],
        )
        y_after_table = caption_y + 10 + 24 * 4
        _draw_paragraph(
            fitz,
            page,
            "表 2 中，2023 年市场震荡导致年度收益率为负；2024 年起组合收益回升，夏普比率连续两年提高。",
            top=y_after_table + 26,
        )

        doc.save(str(target), garbage=4, deflate=True)
    finally:
        doc.close()
    return target


if __name__ == "__main__":  # pragma: no cover
    print(build_demo_pdf(Path("data/pdf_corpus") / PDF_FILENAME))
