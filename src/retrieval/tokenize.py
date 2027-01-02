"""Lightweight tokenizer shared by BM25, hashed embeddings, and faithfulness."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "and",
        "or",
        "to",
        "in",
        "on",
        "for",
        "is",
        "are",
        "was",
        "were",
        "be",
        "by",
        "with",
        "as",
        "at",
        "from",
        "that",
        "this",
        "it",
        "its",
        "into",
        "than",
        "then",
        "what",
        "which",
        "when",
        "how",
        "why",
        "does",
        "do",
        "did",
        "can",
        "using",
        "use",
        "used",
    }
)


def tokenize(text: str, *, drop_stopwords: bool = False) -> list[str]:
    tokens = [match.group(0).lower() for match in _TOKEN_RE.finditer(text or "")]
    if drop_stopwords:
        return [token for token in tokens if token not in _STOPWORDS]
    return tokens
