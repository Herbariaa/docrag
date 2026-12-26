"""Text normalisation and the single tokenizer used by every component.

The tokenizer is deliberately dependency-free and deterministic.  It emits
Chinese character bigrams (plus unigrams for one-character spans) and
lower-cased ASCII words.  Keeping one tokenizer for BM25, hashing embeddings
and the lexical reranker makes sparse and dense scores comparable.
"""

from __future__ import annotations

import re
import unicodedata

_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_ASCII_WORD = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"

_STOPWORDS_ZH = {
    "的", "了", "是", "在", "和", "与", "及", "对", "为", "中", "可", "以",
    "或", "等", "将", "按", "其", "之", "有", "并", "被", "由", "于", "从",
    "到", "把", "也", "都", "就", "而", "这", "那", "个", "们",
}
_STOPWORDS_EN = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is",
    "are", "be", "by", "with", "as", "at", "from", "that", "this", "it",
}

_WORD_RE = re.compile(rf"([{_CJK}]+)|([a-z0-9]+(?:[._-][a-z0-9]+)*)")


def normalize_text(text: str) -> str:
    """NFKC-normalise, lower-case and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"[ \t\r\f\v]+", " ", text)


def tokenize(text: str) -> list[str]:
    """Return retrieval tokens for mixed Chinese/English text.

    Examples
    --------
    >>> tokenize("私募基金 Private Fund 的净值")
    ['私募', '募基', '基金', 'private', 'fund', '净值']
    """
    norm = normalize_text(text)
    tokens: list[str] = []
    for match in _WORD_RE.finditer(norm):
        cjk, ascii_word = match.groups()
        if cjk:
            if len(cjk) == 1:
                if cjk not in _STOPWORDS_ZH:
                    tokens.append(cjk)
                continue
            for i in range(len(cjk) - 1):
                bigram = cjk[i : i + 2]
                if bigram in _STOPWORDS_ZH:
                    continue
                tokens.append(bigram)
        elif ascii_word and ascii_word not in _STOPWORDS_EN:
            tokens.append(ascii_word)
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split Chinese/English prose into sentences without external deps."""
    pieces = re.split(r"(?<=[。！？!?；;])|\n+", text)
    return [p.strip() for p in pieces if p and p.strip()]


def bigrams(tokens: list[str]) -> list[str]:
    """Adjacent token pairs, used to measure phrase-level overlap."""
    return [f"{tokens[i]}|{tokens[i + 1]}" for i in range(len(tokens) - 1)]
