"""The PDF extra is optional: without PyMuPDF the default paths still work.

These tests run whether or not PyMuPDF is installed; they block ``pymupdf`` /
``fitz`` imports in a subprocess (and via monkeypatch in-process).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from docrag.chunking import chunk_document
from docrag.loaders import load_corpus
from docrag.pdf_loader import PDFDependencyError, load_pdf


def test_missing_pymupdf_raises_clear_error(tmp_path, monkeypatch) -> None:
    for name in ("pymupdf", "fitz"):
        monkeypatch.setitem(sys.modules, name, None)

    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    with pytest.raises(PDFDependencyError) as excinfo:
        load_pdf(pdf)
    assert isinstance(excinfo.value, ImportError)
    message = str(excinfo.value)
    assert "PyMuPDF" in message
    assert 'pip install -e ".[pdf]"' in message

    # Directory loading surfaces the same clear error for a PDF file...
    (tmp_path / "notes.md").write_text("# Notes\n\nPlain markdown still loads.\n", encoding="utf-8")
    with pytest.raises(PDFDependencyError):
        load_corpus(tmp_path)

    # ...while Markdown-only paths are untouched without the extra.
    markdown_only = tmp_path / "markdown_only"
    markdown_only.mkdir()
    (markdown_only / "notes.md").write_text("# Notes\n\nPlain markdown still loads.\n", encoding="utf-8")
    documents = load_corpus(markdown_only)
    assert [document.doc_id for document in documents] == ["notes"]
    chunks = chunk_document(documents[0])
    assert chunks and chunks[0].metadata.get("block_type") is None
    assert "page" not in chunks[0].metadata


def test_importing_docrag_does_not_require_pymupdf(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "guide.md").write_text(
        "# 指南\n\n## 最大回撤\n最大回撤衡量净值从历史高点到随后低点的最大跌幅。\n",
        encoding="utf-8",
    )
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    code = """
import importlib.abc
import sys

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"pymupdf", "fitz"}:
            raise ModuleNotFoundError(fullname)
        return None

sys.meta_path.insert(0, Blocker())
sys.path.insert(0, sys.argv[1])

import docrag
from docrag.loaders import load_corpus
from docrag.pdf_loader import PDFDependencyError, load_pdf
from docrag.pipeline import RagPipeline

pipeline = RagPipeline()
count = pipeline.index(load_corpus(sys.argv[2]))
assert count > 0
answer = pipeline.answer("最大回撤怎么衡量", top_k=1, use_llm=False)
assert answer.citations and answer.citations[0].page is None
assert "bbox" not in answer.citations[0].to_dict() or answer.citations[0].bbox is None

try:
    load_pdf(sys.argv[3])
except PDFDependencyError as exc:
    assert "PyMuPDF" in str(exc) and "pip install -e" in str(exc)
else:
    raise SystemExit("load_pdf should require the optional extra")
print("ok")
"""
    root = str(Path(__file__).resolve().parents[1])
    result = subprocess.run(
        [sys.executable, "-c", code, root, str(corpus), str(pdf)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith("ok")
