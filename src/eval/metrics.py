"""Ranking metrics for retrieval evaluation."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    relevant = {item for item in relevant_ids}
    if not relevant:
        return 0.0
    top = list(retrieved_ids)[:k]
    hits = sum(1 for chunk_id in top if chunk_id in relevant)
    return hits / len(relevant)


def dcg_at_k(gains: Sequence[float], k: int) -> float:
    total = 0.0
    for index, gain in enumerate(list(gains)[:k], start=1):
        total += (2.0**gain - 1.0) / math.log2(index + 1.0)
    return total


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance: Mapping[str, float],
    k: int,
) -> float:
    gains = [float(relevance.get(chunk_id, 0.0)) for chunk_id in list(retrieved_ids)[:k]]
    ideal = sorted((float(value) for value in relevance.values()), reverse=True)
    ideal_dcg = dcg_at_k(ideal, k)
    if ideal_dcg == 0.0:
        return 0.0
    return dcg_at_k(gains, k) / ideal_dcg


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
