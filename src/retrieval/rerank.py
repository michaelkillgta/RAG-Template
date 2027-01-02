"""Candidate rerankers: lexical overlap (offline) or optional cross-encoder."""

from __future__ import annotations

from retrieval.tokenize import tokenize
from retrieval.types import SearchHit


def lexical_overlap_score(query: str, passage: str) -> float:
    """Token F1 between query and passage, used as an offline rerank signal."""
    query_tokens = set(tokenize(query, drop_stopwords=True))
    passage_tokens = set(tokenize(passage, drop_stopwords=True))
    if not query_tokens or not passage_tokens:
        return 0.0
    overlap = len(query_tokens & passage_tokens)
    precision = overlap / len(passage_tokens)
    recall = overlap / len(query_tokens)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def rerank_lexical(query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
    """Rerank fused candidates with query-passage lexical overlap plus prior score."""
    rescored: list[SearchHit] = []
    for hit in hits:
        overlap = lexical_overlap_score(query, hit.text)
        # Blend the retrieval prior with lexical evidence so ties stay stable.
        score = 0.65 * overlap + 0.35 * _normalize_prior(hit.score, hits)
        rescored.append(
            SearchHit(
                chunk_id=hit.chunk_id,
                text=hit.text,
                metadata=dict(hit.metadata),
                score=score,
                source="rerank",
            )
        )
    rescored.sort(key=lambda item: item.score, reverse=True)
    return rescored[:top_k]


def _normalize_prior(score: float, hits: list[SearchHit]) -> float:
    values = [hit.score for hit in hits]
    if not values:
        return 0.0
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return 1.0
    return (score - lo) / (hi - lo)


class CrossEncoderReranker:
    """Optional BGE reranker. Loaded only when explicitly requested."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        pairs = [(query, hit.text) for hit in hits]
        scores = self._model.predict(pairs)
        rescored = [
            SearchHit(
                chunk_id=hit.chunk_id,
                text=hit.text,
                metadata=dict(hit.metadata),
                score=float(score),
                source="rerank",
            )
            for hit, score in zip(hits, scores)
        ]
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored[:top_k]
