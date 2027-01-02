"""CLI runner for the retrieval evaluation harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from eval.runner import evaluate, format_results_table, write_report  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare dense, hybrid BM25+dense, and reranked retrieval. "
            "Reports recall@k, nDCG@k, and citation faithfulness."
        )
    )
    parser.add_argument(
        "--dataset",
        default="sample",
        help="sample | full | path to a QA JSONL file (default: sample)",
    )
    parser.add_argument("--qa", type=Path, default=None, help="Optional QA JSONL path")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Optional corpus JSONL path (required for offline/full dumps)",
    )
    parser.add_argument(
        "--backend",
        default="sample",
        choices=("sample", "supabase", "chroma", "auto"),
        help="Retrieval backend (default: sample)",
    )
    parser.add_argument(
        "--embedder",
        default="auto",
        help="auto | bge-m3 | hashed-offline (default: auto)",
    )
    parser.add_argument(
        "--reranker",
        default="lexical",
        choices=("lexical", "cross-encoder"),
        help="Reranker used by the rerank strategy (default: lexical)",
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[5, 10],
        help="Cutoff values for recall/nDCG/faithfulness (default: 5 10)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the full JSON report",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full JSON report instead of the markdown table",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = evaluate(
        dataset=args.dataset,
        qa_path=args.qa,
        corpus_path=args.corpus,
        backend=args.backend,
        embedder_name=args.embedder,
        ks=tuple(args.k),
        reranker=args.reranker,
    )
    if args.output:
        write_report(report, args.output)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(report["notes"])
        print(
            f"dataset={report['dataset']} questions={report['n_questions']} "
            f"backend={report['backend']} embedder={report['embedder']}"
        )
        print()
        print(format_results_table(report))
        if args.output:
            print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
