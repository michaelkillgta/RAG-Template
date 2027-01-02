"""Rank fusion for hybrid retrieval."""

from __future__ import annotations

from retrieval.types import SearchHit


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchHit]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[SearchHit]:
    """
    Reciprocal Rank Fusion (Cormack et al.).

    score(d) = sum_i 1 / (k + rank_i(d))
    """
    fused: dict[str, SearchHit] = {}
    scores: dict[str, float] = {}

    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            if hit.chunk_id not in fused:
                fused[hit.chunk_id] = SearchHit(
                    chunk_id=hit.chunk_id,
                    text=hit.text,
                    metadata=dict(hit.metadata),
                    score=0.0,
                    source="hybrid",
                )

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    results: list[SearchHit] = []
    for chunk_id, score in ordered:
        hit = fused[chunk_id]
        hit.score = score
        hit.source = "hybrid"
        results.append(hit)
        if top_k is not None and len(results) >= top_k:
            break
    return results
