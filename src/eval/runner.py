"""Run retrieval evaluation across dense, hybrid, and reranked modes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.dataset import load_jsonl, resolve_dataset_paths, validate_qa_item
from eval.faithfulness import citation_faithfulness
from eval.metrics import mean, ndcg_at_k, recall_at_k
from retrieval.embeddings import resolve_embedder
from retrieval.memory_store import MemoryCorpus
from retrieval.pipeline import search_textbook

STRATEGIES = ("dense", "hybrid", "rerank")
DEFAULT_KS = (5, 10)


def extractive_answer(passages: list[str], max_chars: int = 600) -> str:
    """Offline stand-in answer built from retrieved passages."""
    text = " ".join(passage.strip() for passage in passages if passage.strip())
    return text[:max_chars]


def evaluate(
    *,
    dataset: str = "sample",
    qa_path: Path | None = None,
    corpus_path: Path | None = None,
    backend: str = "sample",
    embedder_name: str = "auto",
    ks: tuple[int, ...] = DEFAULT_KS,
    strategies: tuple[str, ...] = STRATEGIES,
    reranker: str = "lexical",
) -> dict[str, Any]:
    qa_file, corpus_file, label = resolve_dataset_paths(
        dataset, qa_path=qa_path, corpus_path=corpus_path
    )
    if not qa_file.exists():
        raise FileNotFoundError(
            f"QA file not found: {qa_file}. See eval/full/README.md for the full-run format."
        )

    items = load_jsonl(qa_file)
    for item in items:
        validate_qa_item(item)

    embedder = resolve_embedder(embedder_name)
    corpus = None
    resolved_backend = backend
    if corpus_file and Path(corpus_file).exists():
        corpus = MemoryCorpus.from_jsonl(Path(corpus_file), embedder)
        resolved_backend = "sample"
    elif backend == "sample":
        raise FileNotFoundError(
            "Sample/offline evaluation needs a corpus JSONL next to the QA file."
        )

    per_strategy: dict[str, Any] = {}
    for strategy in strategies:
        per_strategy[strategy] = _evaluate_strategy(
            items,
            strategy=strategy,
            backend=resolved_backend,
            embedder_name=embedder.name,
            corpus=corpus,
            ks=ks,
            reranker=reranker,
        )

    return {
        "dataset": label,
        "n_questions": len(items),
        "backend": resolved_backend,
        "embedder": embedder.name,
        "reranker": reranker,
        "ks": list(ks),
        "strategies": per_strategy,
        "notes": _notes(label, embedder.name),
    }


def _evaluate_strategy(
    items: list[dict[str, Any]],
    *,
    strategy: str,
    backend: str,
    embedder_name: str,
    corpus: MemoryCorpus | None,
    ks: tuple[int, ...],
    reranker: str,
) -> dict[str, Any]:
    max_k = max(ks)
    per_question: list[dict[str, Any]] = []

    for item in items:
        hits = search_textbook(
            item["question"],
            grade=item["grade"],
            subject=item["subject"],
            top_k=max_k,
            mode=strategy,
            backend=backend,
            embedder_name=embedder_name,
            corpus=corpus,
            reranker=reranker,
        )
        retrieved_ids = [hit.chunk_id for hit in hits]
        relevant = {str(key): float(value) for key, value in item["relevant"].items()}
        gold_citations = [str(cid) for cid in item.get("gold_citations") or list(relevant)]
        cited_passages = [hit.text for hit in hits[: max(ks)]]
        answer = item.get("generated_answer") or extractive_answer(cited_passages)

        metrics: dict[str, float] = {}
        for k in ks:
            metrics[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant.keys(), k)
            metrics[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, relevant, k)
            faith = citation_faithfulness(
                retrieved_ids=retrieved_ids,
                gold_citation_ids=gold_citations,
                answer=answer,
                cited_passages=[hit.text for hit in hits[:k]],
                k=k,
            )
            metrics[f"citation_faithfulness@{k}"] = faith["citation_faithfulness"]
            metrics[f"citation_recall@{k}"] = faith["citation_recall"]
            metrics[f"citation_precision@{k}"] = faith["citation_precision"]
            metrics[f"answer_support@{k}"] = faith["answer_support"]

        per_question.append(
            {
                "id": item["id"],
                "retrieved_ids": retrieved_ids,
                "metrics": metrics,
            }
        )

    aggregate = {
        key: mean([row["metrics"][key] for row in per_question])
        for key in per_question[0]["metrics"]
    } if per_question else {}

    return {"aggregate": aggregate, "per_question": per_question}


def format_results_table(report: dict[str, Any]) -> str:
    ks = report.get("ks") or list(DEFAULT_KS)
    headers = ["Strategy"]
    for k in ks:
        headers.extend(
            [f"Recall@{k}", f"nDCG@{k}", f"Citation faithfulness@{k}"]
        )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    labels = {
        "dense": "Dense BGE-M3" if report.get("embedder") == "bge-m3" else "Dense (sample embedder)",
        "hybrid": "Hybrid BM25 + dense",
        "rerank": "Hybrid + rerank",
    }
    for strategy, payload in report["strategies"].items():
        row = [labels.get(strategy, strategy)]
        agg = payload["aggregate"]
        for k in ks:
            row.extend(
                [
                    _fmt(agg.get(f"recall@{k}", 0.0)),
                    _fmt(agg.get(f"ndcg@{k}", 0.0)),
                    _fmt(agg.get(f"citation_faithfulness@{k}", 0.0)),
                ]
            )
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _notes(label: str, embedder: str) -> str:
    if label == "sample":
        return (
            "SAMPLE SET ONLY. These numbers come from the bundled NCERT/JEE-style "
            f"QA file using embedder '{embedder}'. They are not full-corpus production scores."
        )
    return (
        "Full-dataset run. Replace README placeholders with these numbers after "
        "evaluating the production index."
    )
