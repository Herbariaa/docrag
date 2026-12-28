#!/usr/bin/env python3
"""Regenerate the synthetic PDF demo corpus (requires the optional ``pdf`` extra)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docrag.pdf_demo import PDF_FILENAME, build_demo_pdf  # noqa: E402


def main() -> int:
    target = build_demo_pdf(ROOT / "data" / "pdf_corpus" / PDF_FILENAME)
    print(f"wrote {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
