"""Pytest path setup and shared fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def sample_corpus_path() -> Path:
    return ROOT / "eval" / "sample" / "corpus.jsonl"


@pytest.fixture
def sample_qa_path() -> Path:
    return ROOT / "eval" / "sample" / "qa.jsonl"
