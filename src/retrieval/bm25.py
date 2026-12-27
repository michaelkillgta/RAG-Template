"""Okapi BM25 sparse retriever (pure Python, no extra index service)."""

from __future__ import annotations

import math
from collections import Counter

from retrieval.tokenize import tokenize


class BM25Index:
    """In-memory BM25 index over a list of documents."""

    def __init__(
        self,
        documents: list[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(doc) for doc in documents]
        self.doc_len = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.doc_tf = [Counter(tokens) for tokens in self.doc_tokens]
        self.df: Counter[str] = Counter()
        for tf in self.doc_tf:
            self.df.update(tf.keys())
        self.n_docs = len(documents)

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        # Robertson-Sparck Jones IDF with a +1 floor so scores stay non-negative.
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def score(self, query: str, doc_index: int) -> float:
        if doc_index < 0 or doc_index >= self.n_docs:
            return 0.0
        query_terms = tokenize(query)
        if not query_terms or self.avgdl == 0.0:
            return 0.0
        tf = self.doc_tf[doc_index]
        dl = self.doc_len[doc_index]
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            score += self.idf(term) * (freq * (self.k1 + 1.0) / denom)
        return score

    def scores(self, query: str) -> list[float]:
        return [self.score(query, i) for i in range(self.n_docs)]

    def rank(self, query: str, top_k: int | None = None) -> list[tuple[int, float]]:
        ranked = sorted(
            ((i, score) for i, score in enumerate(self.scores(query))),
            key=lambda item: item[1],
            reverse=True,
        )
        if top_k is not None:
            ranked = ranked[:top_k]
        return ranked
