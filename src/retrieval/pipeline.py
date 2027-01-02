"""Unified textbook search over sample, Chroma, or Supabase backends."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Callable

from retrieval.embeddings import resolve_embedder
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.memory_store import MemoryCorpus
from retrieval.rerank import CrossEncoderReranker, rerank_lexical
from retrieval.types import (
    SearchHit,
    normalize_grade,
    normalize_mode,
    normalize_subject,
)

MAX_QUERY_CHARS = 1200
SAMPLE_CORPUS_PATH = (
    Path(__file__).resolve().parent.parent.parent / "eval" / "sample" / "corpus.jsonl"
)
_SAMPLE_CORPUS_CACHE: dict[str, MemoryCorpus] = {}

LiveQueryFn = Callable[..., list[dict[str, Any]]]


def search_textbook(
    query: str,
    *,
    grade: int | str | None = None,
    subject: str | None = None,
    top_k: int = 8,
    mode: str = "hybrid",
    backend: str = "auto",
    embedder_name: str = "auto",
    corpus: MemoryCorpus | None = None,
    live_query: LiveQueryFn | None = None,
    reranker: str = "lexical",
) -> list[SearchHit]:
    """
    Search textbook chunks with optional grade/subject filters.

    Modes:
        dense  — BGE-M3 (or hashed offline) vector search
        hybrid — BM25 + dense fused with Reciprocal Rank Fusion
        rerank — hybrid candidates reranked (lexical offline, or cross-encoder)
    """
    query = (query or "").strip()
    if not query:
        raise ValueError("query must be a non-empty string.")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(
            f"query exceeds {MAX_QUERY_CHARS} characters ({len(query)})."
        )
    if top_k < 1 or top_k > 50:
        raise ValueError("top_k must be between 1 and 50.")

    grade_level = normalize_grade(grade)
    subject_name = normalize_subject(subject)
    mode_name = normalize_mode(mode)
    candidate_k = max(top_k * 3, 12)

    resolved_backend = _resolve_backend(backend)
    if resolved_backend == "sample":
        store = corpus or _load_sample_corpus(embedder_name)
        return _search_memory(
            store,
            query,
            grade=grade_level,
            subject=subject_name,
            top_k=top_k,
            candidate_k=candidate_k,
            mode=mode_name,
            reranker=reranker,
        )

    return _search_live(
        query,
        grade=grade_level,
        subject=subject_name,
        top_k=top_k,
        candidate_k=candidate_k,
        mode=mode_name,
        backend=resolved_backend,
        embedder_name=embedder_name,
        live_query=live_query,
        reranker=reranker,
    )


def _resolve_backend(backend: str) -> str:
    requested = (backend or "auto").strip().lower()
    env_backend = os.getenv("TESTBEE_MCP_BACKEND", "").strip().lower()
    if requested == "auto" and env_backend:
        requested = env_backend
    if requested in {"sample", "memory", "offline"}:
        return "sample"
    if requested in {"supabase", "chroma"}:
        return requested
    if requested != "auto":
        raise ValueError(
            "Unknown backend. Use auto, sample, supabase, or chroma."
        )
    if os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"):
        return "supabase"
    return "sample"


def _load_sample_corpus(embedder_name: str) -> MemoryCorpus:
    embedder = resolve_embedder(embedder_name)
    cached = _SAMPLE_CORPUS_CACHE.get(embedder.name)
    if cached is not None:
        return cached
    corpus = MemoryCorpus.from_jsonl(SAMPLE_CORPUS_PATH, embedder)
    _SAMPLE_CORPUS_CACHE[embedder.name] = corpus
    return corpus


def _search_memory(
    store: MemoryCorpus,
    query: str,
    *,
    grade: int | None,
    subject: str | None,
    top_k: int,
    candidate_k: int,
    mode: str,
    reranker: str,
) -> list[SearchHit]:
    if mode == "dense":
        return store.dense_search(
            query, grade=grade, subject=subject, top_k=top_k
        )

    dense_hits = store.dense_search(
        query, grade=grade, subject=subject, top_k=candidate_k
    )
    bm25_hits = store.bm25_search(
        query, grade=grade, subject=subject, top_k=candidate_k
    )
    fused = reciprocal_rank_fusion(
        [dense_hits, bm25_hits],
        top_k=candidate_k if mode == "rerank" else top_k,
    )
    if mode == "hybrid":
        return fused[:top_k]
    return _rerank(query, fused, top_k=top_k, reranker=reranker)


def _search_live(
    query: str,
    *,
    grade: int | None,
    subject: str | None,
    top_k: int,
    candidate_k: int,
    mode: str,
    backend: str,
    embedder_name: str,
    live_query: LiveQueryFn | None,
    reranker: str,
) -> list[SearchHit]:
    if grade is None or subject is None:
        raise ValueError(
            "Live retrieval requires both grade and subject filters."
        )

    query_fn = live_query or _default_live_query(backend)
    embedder = resolve_embedder(
        "bge-m3" if embedder_name == "auto" else embedder_name
    )
    query_embedding = embedder.embed([query])[0]
    fetch_k = candidate_k if mode != "dense" else top_k
    raw_hits = query_fn(
        query_embedding=query_embedding,
        filters={"grade_level": grade, "subject": subject},
        n_results=fetch_k,
        query_text=query,
    )
    dense_hits = [_from_live_row(row, backend) for row in raw_hits]

    if mode == "dense":
        return dense_hits[:top_k]

    bm25_hits = _bm25_over_candidates(query, dense_hits)
    fused = reciprocal_rank_fusion(
        [dense_hits, bm25_hits],
        top_k=candidate_k if mode == "rerank" else top_k,
    )
    if mode == "hybrid":
        return fused[:top_k]
    return _rerank(query, fused, top_k=top_k, reranker=reranker)


def _default_live_query(backend: str) -> LiveQueryFn:
    if backend == "supabase":
        import supabase_retrieve as retrieve
    else:
        import retrieve

    collection = retrieve.get_or_create_collection()

    def _query(
        *,
        query_embedding: list[float],
        filters: dict[str, Any],
        n_results: int,
        query_text: str = "",
    ) -> list[dict[str, Any]]:
        del query_text
        return retrieve.query_collection(
            collection=collection,
            query_embedding=query_embedding,
            filters=filters,
            n_results=n_results,
        )

    return _query


def _from_live_row(row: dict[str, Any], backend: str) -> SearchHit:
    metadata = dict(row.get("metadata") or {})
    text = str(row.get("text", ""))
    chunk_id = str(
        row.get("id")
        or metadata.get("chunk_id")
        or (
            f"{metadata.get('source_file', 'chunk')}:"
            f"{metadata.get('page_number', '')}:"
            f"{hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]}"
        )
    )
    raw_score = float(row.get("distance", 0.0))
    # Chroma returns cosine distance (lower is better); convert to similarity.
    score = (1.0 - raw_score) if backend == "chroma" else raw_score
    return SearchHit(
        chunk_id=chunk_id,
        text=str(row.get("text", "")),
        metadata=metadata,
        score=score,
        source="dense",
    )


def _bm25_over_candidates(query: str, hits: list[SearchHit]) -> list[SearchHit]:
    from retrieval.bm25 import BM25Index

    if not hits:
        return []
    index = BM25Index([hit.text for hit in hits])
    ranked = index.rank(query)
    return [
        SearchHit(
            chunk_id=hits[i].chunk_id,
            text=hits[i].text,
            metadata=dict(hits[i].metadata),
            score=score,
            source="bm25",
        )
        for i, score in ranked
    ]


def _rerank(
    query: str,
    hits: list[SearchHit],
    *,
    top_k: int,
    reranker: str,
) -> list[SearchHit]:
    choice = (reranker or "lexical").strip().lower()
    if choice in {"cross-encoder", "bge-reranker", "cross_encoder"}:
        encoder = CrossEncoderReranker()
        return encoder.rerank(query, hits, top_k)
    return rerank_lexical(query, hits, top_k)


def hits_to_chunk_dicts(hits: list[SearchHit]) -> list[dict[str, Any]]:
    return [hit.to_chunk_dict() for hit in hits]
