"""MCP tool implementations for textbook search and cited answers.

These functions are independent of the MCP transport so unit tests can call
them with mocked retrieval and generation backends.
"""

from __future__ import annotations

import os
from typing import Any, Callable

from retrieval.pipeline import MAX_QUERY_CHARS, hits_to_chunk_dicts, search_textbook
from retrieval.types import SearchHit, normalize_grade, normalize_mode, normalize_subject

SearchFn = Callable[..., list[SearchHit]]
GenerateFn = Callable[..., str]


def search_textbook_tool(
    query: str,
    grade: int | None = 12,
    subject: str | None = "Physics",
    top_k: int = 5,
    mode: str = "hybrid",
    *,
    search_fn: SearchFn | None = None,
) -> dict[str, Any]:
    """Search ingested textbook chunks with grade and subject filters."""
    query = _validate_query(query)
    grade_level = normalize_grade(grade)
    subject_name = normalize_subject(subject)
    mode_name = normalize_mode(mode)
    if top_k < 1 or top_k > 20:
        raise ValueError("top_k must be between 1 and 20.")

    finder = search_fn or search_textbook
    hits = finder(
        query,
        grade=grade_level,
        subject=subject_name,
        top_k=top_k,
        mode=mode_name,
        backend=os.getenv("TESTBEE_MCP_BACKEND", "auto"),
    )
    return {
        "query": query,
        "grade": grade_level,
        "subject": subject_name,
        "mode": mode_name,
        "count": len(hits),
        "results": [
            {
                "chunk_id": hit.chunk_id,
                "score": round(float(hit.score), 6),
                "text": hit.text,
                "citation": hit.citation(),
            }
            for hit in hits
        ],
    }


def answer_with_citations_tool(
    query: str,
    grade: int | None = 12,
    subject: str | None = "Physics",
    curriculum: str = "CBSE",
    top_k: int = 6,
    mode: str = "rerank",
    *,
    search_fn: SearchFn | None = None,
    generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """Retrieve passages and generate an answer that includes citations."""
    query = _validate_query(query)
    grade_level = normalize_grade(grade)
    subject_name = normalize_subject(subject)
    mode_name = normalize_mode(mode)
    curriculum_name = _normalize_curriculum(curriculum)
    if top_k < 1 or top_k > 12:
        raise ValueError("top_k must be between 1 and 12.")

    finder = search_fn or search_textbook
    hits = finder(
        query,
        grade=grade_level,
        subject=subject_name,
        top_k=top_k,
        mode=mode_name,
        backend=os.getenv("TESTBEE_MCP_BACKEND", "auto"),
    )
    citations = [hit.citation() | {"excerpt": hit.text[:280]} for hit in hits]
    chunks = hits_to_chunk_dicts(hits)

    generation_mode = "llm"
    if generate_fn is not None:
        answer = generate_fn(query, chunks, curriculum_name)
    else:
        answer, generation_mode = _generate_answer(query, chunks, curriculum_name)

    return {
        "query": query,
        "grade": grade_level,
        "subject": subject_name,
        "curriculum": curriculum_name,
        "mode": mode_name,
        "generation": generation_mode,
        "answer": answer,
        "citations": citations,
    }


def _validate_query(query: str) -> str:
    text = (query or "").strip()
    if not text:
        raise ValueError("query must be a non-empty string.")
    if len(text) > MAX_QUERY_CHARS:
        raise ValueError(
            f"query exceeds {MAX_QUERY_CHARS} characters ({len(text)})."
        )
    return text


def _normalize_curriculum(curriculum: str | None) -> str:
    value = (curriculum or "CBSE").strip()
    aliases = {
        "cbse": "CBSE",
        "jee_main": "JEE_Main",
        "jee-main": "JEE_Main",
        "jee main": "JEE_Main",
        "jee_advanced": "JEE_Advanced",
        "jee-advanced": "JEE_Advanced",
        "jee advanced": "JEE_Advanced",
    }
    mapped = aliases.get(value.lower(), value)
    if mapped not in {"CBSE", "JEE_Main", "JEE_Advanced"}:
        raise ValueError("curriculum must be CBSE, JEE_Main, or JEE_Advanced.")
    return mapped


def _generate_answer(
    query: str,
    chunks: list[dict[str, Any]],
    curriculum: str,
) -> tuple[str, str]:
    api_key = os.getenv("SARVAM_API_KEY")
    if api_key:
        import generate

        # Sample and Supabase scores are similarities (higher is better).
        # Chroma distances are converted to similarities in the pipeline.
        answer = generate.generate_answer(
            query,
            chunks,
            curriculum,
            retrieval_score_higher_is_better=True,
        )
        return answer, "llm"

    if not chunks:
        return (
            "No relevant textbook passages were retrieved for this grade and subject.",
            "extractive_fallback",
        )
    excerpts = []
    for i, chunk in enumerate(chunks[:3], start=1):
        meta = chunk.get("metadata") or {}
        chapter = meta.get("chapter", "Unknown chapter")
        page = meta.get("page_number")
        cite = f"{chapter}" + (f", page {page}" if page is not None else "")
        excerpts.append(f"[{i}] ({cite}) {chunk.get('text', '').strip()}")
    answer = (
        "SARVAM_API_KEY is not set, so this is an extractive fallback built from "
        "the retrieved passages:\n\n" + "\n\n".join(excerpts)
    )
    return answer, "extractive_fallback"
