"""Shared retrieval data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_GRADES = (11, 12)
VALID_SUBJECTS = ("Physics", "Chemistry", "Maths")
VALID_MODES = ("dense", "hybrid", "rerank")


def normalize_subject(subject: str | None) -> str | None:
    """Normalize subject labels to the metadata values used at ingest time."""
    if subject is None:
        return None
    raw = subject.strip()
    if not raw:
        return None
    titled = raw[0].upper() + raw[1:].lower() if len(raw) > 1 else raw.upper()
    if titled == "Math":
        titled = "Maths"
    if titled not in VALID_SUBJECTS:
        raise ValueError(
            f"Unknown subject '{subject}'. Use: {', '.join(VALID_SUBJECTS)}."
        )
    return titled


def normalize_grade(grade: int | str | None) -> int | None:
    """Accept 11/12 as int or numeric string."""
    if grade is None or grade == "":
        return None
    value = int(grade)
    if value not in VALID_GRADES:
        raise ValueError("Only grades 11 and 12 are supported.")
    return value


def normalize_mode(mode: str | None) -> str:
    value = (mode or "hybrid").strip().lower()
    aliases = {
        "bge": "dense",
        "bge-m3": "dense",
        "dense_bge_m3": "dense",
        "bm25+dense": "hybrid",
        "hybrid_bm25_dense": "hybrid",
        "reranked": "rerank",
        "hybrid+rerank": "rerank",
    }
    value = aliases.get(value, value)
    if value not in VALID_MODES:
        raise ValueError(
            f"Unknown retrieval mode '{mode}'. Use: {', '.join(VALID_MODES)}."
        )
    return value


@dataclass
class SearchHit:
    """One retrieved textbook chunk with a unified score (higher is better)."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    source: str = "dense"

    def citation(self) -> dict[str, Any]:
        meta = self.metadata or {}
        return {
            "chunk_id": self.chunk_id,
            "source_file": meta.get("source_file"),
            "chapter": meta.get("chapter"),
            "page_number": meta.get("page_number"),
            "section_heading": meta.get("section_heading"),
            "grade_level": meta.get("grade_level"),
            "subject": meta.get("subject"),
            "curriculum": meta.get("curriculum"),
        }

    def to_chunk_dict(self) -> dict[str, Any]:
        """Match the retrieve.query_collection() chunk contract used by generate.py."""
        return {
            "id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata,
            "distance": self.score,
        }
