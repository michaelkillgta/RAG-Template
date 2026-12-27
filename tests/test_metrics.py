"""Unit tests for ranking and faithfulness metrics."""

from eval.faithfulness import (
    answer_support_score,
    citation_faithfulness,
    citation_precision_at_k,
    citation_recall_at_k,
)
from eval.metrics import ndcg_at_k, recall_at_k


def test_recall_at_k_partial_hit():
    retrieved = ["a", "b", "c", "d"]
    relevant = ["b", "d", "z"]
    assert recall_at_k(retrieved, relevant, 2) == 1 / 3
    assert recall_at_k(retrieved, relevant, 4) == 2 / 3


def test_recall_at_k_empty_relevant():
    assert recall_at_k(["a"], [], 5) == 0.0


def test_ndcg_at_k_perfect_ranking():
    relevance = {"a": 3, "b": 2, "c": 1}
    assert ndcg_at_k(["a", "b", "c"], relevance, 3) == 1.0


def test_ndcg_at_k_rewards_higher_ranks():
    relevance = {"gold": 3, "other": 0}
    high = ndcg_at_k(["gold", "other"], relevance, 2)
    low = ndcg_at_k(["other", "gold"], relevance, 2)
    assert high > low


def test_citation_recall_and_precision():
    retrieved = ["p11-newton2", "p11-newton3", "p11-errors"]
    gold = ["p11-newton2"]
    assert citation_recall_at_k(retrieved, gold, 1) == 1.0
    assert citation_precision_at_k(retrieved, gold, 2) == 0.5


def test_answer_support_and_faithfulness_blend():
    passages = ["Newton's second law states that net force equals mass times acceleration."]
    answer = "Net force equals mass times acceleration."
    support = answer_support_score(answer, passages)
    assert support > 0.7
    faith = citation_faithfulness(
        retrieved_ids=["p11-newton2"],
        gold_citation_ids=["p11-newton2"],
        answer=answer,
        cited_passages=passages,
        k=1,
    )
    assert faith["citation_recall"] == 1.0
    assert faith["citation_faithfulness"] > 0.7
