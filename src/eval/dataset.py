"""Load evaluation datasets and the matching sample corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import PROJECT_ROOT

SAMPLE_DIR = PROJECT_ROOT / "eval" / "sample"
FULL_DIR = PROJECT_ROOT / "eval" / "full"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_no}") from exc
    return rows


def resolve_dataset_paths(
    dataset: str,
    *,
    qa_path: Path | None = None,
    corpus_path: Path | None = None,
) -> tuple[Path, Path | None, str]:
    """
    Return (qa_path, corpus_path, label).

    dataset:
        sample — bundled NCERT/JEE-style sample set
        full   — eval/full/qa.jsonl (and optional corpus.jsonl)
        or a filesystem path to a QA JSONL file
    """
    if qa_path is not None:
        return qa_path, corpus_path, str(qa_path)

    key = dataset.strip().lower()
    if key == "sample":
        return SAMPLE_DIR / "qa.jsonl", SAMPLE_DIR / "corpus.jsonl", "sample"
    if key == "full":
        qa = FULL_DIR / "qa.jsonl"
        corpus = FULL_DIR / "corpus.jsonl"
        return qa, corpus if corpus.exists() else corpus_path, "full"

    path = Path(dataset)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset '{dataset}' not found. Use sample, full, or a JSONL path."
        )
    sibling_corpus = path.with_name("corpus.jsonl")
    return path, corpus_path or (sibling_corpus if sibling_corpus.exists() else None), str(path)


def validate_qa_item(item: dict[str, Any]) -> None:
    required = ("id", "question", "grade", "subject", "relevant")
    missing = [field for field in required if field not in item]
    if missing:
        raise ValueError(f"QA item missing fields {missing}: {item.get('id')}")
    if not isinstance(item["relevant"], dict) or not item["relevant"]:
        raise ValueError(f"QA item {item['id']} needs a non-empty relevant map.")
