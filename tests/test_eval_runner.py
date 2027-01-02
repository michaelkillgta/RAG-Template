"""Sample evaluation harness runs offline and reports required metrics."""

from eval.dataset import load_jsonl
from eval.runner import evaluate, format_results_table


def test_sample_dataset_is_labelled(sample_qa_path, sample_corpus_path):
    questions = load_jsonl(sample_qa_path)
    corpus = load_jsonl(sample_corpus_path)
    assert len(questions) >= 12
    assert len(corpus) >= 20
    subjects = {item["subject"] for item in questions}
    grades = {item["grade"] for item in questions}
    assert subjects == {"Physics", "Chemistry", "Maths"}
    assert grades == {11, 12}
    corpus_ids = {row["id"] for row in corpus}
    for item in questions:
        assert set(item["relevant"]).issubset(corpus_ids)
        assert set(item["gold_citations"]).issubset(corpus_ids)


def test_sample_eval_reports_all_strategies_and_metrics():
    report = evaluate(
        dataset="sample",
        backend="sample",
        embedder_name="hashed-offline",
        ks=(5, 10),
    )
    assert report["dataset"] == "sample"
    assert "SAMPLE SET ONLY" in report["notes"]
    assert set(report["strategies"]) == {"dense", "hybrid", "rerank"}
    for payload in report["strategies"].values():
        agg = payload["aggregate"]
        for key in (
            "recall@5",
            "ndcg@5",
            "citation_faithfulness@5",
            "recall@10",
            "ndcg@10",
            "citation_faithfulness@10",
        ):
            assert key in agg
            assert 0.0 <= agg[key] <= 1.0
        assert agg["recall@5"] > 0.5
    table = format_results_table(report)
    assert "Recall@5" in table
    assert "nDCG@5" in table
    assert "Citation faithfulness@5" in table
