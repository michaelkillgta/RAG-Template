"""Citation faithfulness metrics for retrieved passages and generated answers."""

from __future__ import annotations

from retrieval.tokenize import tokenize


def citation_recall_at_k(
    retrieved_ids: list[str],
    gold_citation_ids: list[str],
    k: int,
) -> float:
    gold = set(gold_citation_ids)
    if not gold:
        return 0.0
    top = set(retrieved_ids[:k])
    return len(gold & top) / len(gold)


def citation_precision_at_k(
    retrieved_ids: list[str],
    gold_citation_ids: list[str],
    k: int,
) -> float:
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    gold = set(gold_citation_ids)
    return sum(1 for chunk_id in top if chunk_id in gold) / len(top)


def answer_support_score(answer: str, passages: list[str]) -> float:
    """
    Fraction of answer content tokens that appear in the cited passages.

    This is a lexical faithfulness proxy that runs fully offline. Full LLM-as-judge
    faithfulness can be layered on later without changing the metric name in reports.
    """
    answer_tokens = tokenize(answer, drop_stopwords=True)
    if not answer_tokens:
        return 0.0
    support = set()
    for passage in passages:
        support.update(tokenize(passage, drop_stopwords=True))
    if not support:
        return 0.0
    hits = sum(1 for token in answer_tokens if token in support)
    return hits / len(answer_tokens)


def citation_faithfulness(
    *,
    retrieved_ids: list[str],
    gold_citation_ids: list[str],
    answer: str,
    cited_passages: list[str],
    k: int,
) -> dict[str, float]:
    recall = citation_recall_at_k(retrieved_ids, gold_citation_ids, k)
    precision = citation_precision_at_k(retrieved_ids, gold_citation_ids, k)
    support = answer_support_score(answer, cited_passages)
    # Harmonic-style blend: citations must be both retrieved and supportive.
    if recall + support == 0.0:
        blended = 0.0
    else:
        blended = 2.0 * recall * support / (recall + support)
    return {
        "citation_recall": recall,
        "citation_precision": precision,
        "answer_support": support,
        "citation_faithfulness": blended,
    }
