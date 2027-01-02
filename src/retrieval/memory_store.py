"""In-memory textbook corpus used by sample evaluation and the sample MCP backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from retrieval.bm25 import BM25Index
from retrieval.embeddings import Embedder, cosine_similarity
from retrieval.types import SearchHit, normalize_grade, normalize_subject


class MemoryCorpus:
    """Filterable in-memory chunk store with BM25 and dense indexes."""

    def __init__(self, records: list[dict[str, Any]], embedder: Embedder) -> None:
        self.records = records
        self.embedder = embedder
        self._embeddings = embedder.embed([record["text"] for record in records])
        self._bm25 = BM25Index([record["text"] for record in records])

    @classmethod
    def from_jsonl(cls, path: Path, embedder: Embedder) -> "MemoryCorpus":
        records: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return cls(records, embedder)

    def filtered_indices(
        self,
        *,
        grade: int | None = None,
        subject: str | None = None,
    ) -> list[int]:
        grade = normalize_grade(grade)
        subject = normalize_subject(subject)
        indices: list[int] = []
        for i, record in enumerate(self.records):
            meta = record.get("metadata") or {}
            if grade is not None and int(meta.get("grade_level", -1)) != grade:
                continue
            if subject is not None and str(meta.get("subject")) != subject:
                continue
            indices.append(i)
        return indices

    def dense_search(
        self,
        query: str,
        *,
        grade: int | None = None,
        subject: str | None = None,
        top_k: int = 8,
    ) -> list[SearchHit]:
        query_vec = self.embedder.embed([query])[0]
        scored: list[SearchHit] = []
        for i in self.filtered_indices(grade=grade, subject=subject):
            record = self.records[i]
            score = cosine_similarity(query_vec, self._embeddings[i])
            scored.append(self._hit(record, score, source="dense"))
        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:top_k]

    def bm25_search(
        self,
        query: str,
        *,
        grade: int | None = None,
        subject: str | None = None,
        top_k: int = 8,
    ) -> list[SearchHit]:
        allowed = set(self.filtered_indices(grade=grade, subject=subject))
        ranked = [
            (i, score)
            for i, score in self._bm25.rank(query)
            if i in allowed
        ]
        hits = [
            self._hit(self.records[i], score, source="bm25")
            for i, score in ranked[:top_k]
        ]
        return hits

    def _hit(self, record: dict[str, Any], score: float, source: str) -> SearchHit:
        return SearchHit(
            chunk_id=str(record["id"]),
            text=str(record["text"]),
            metadata=dict(record.get("metadata") or {}),
            score=float(score),
            source=source,
        )
