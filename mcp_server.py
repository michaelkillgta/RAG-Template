"""
TestBee textbook RAG MCP server.

Exposes:
    search_textbook
    answer_with_citations

Run from the repository root:

    python mcp_server.py

The process speaks MCP over stdio. Do not print to stdout.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mcp.server import MCPServer  # noqa: E402

from mcp_tools import answer_with_citations_tool, search_textbook_tool  # noqa: E402

logging.basicConfig(level=logging.INFO, stream=sys.stderr)
logger = logging.getLogger("testbee-mcp")

mcp = MCPServer(
    "testbee-rag",
    instructions=(
        "Search Class 11-12 Physics, Chemistry, and Maths textbook chunks and "
        "answer questions with citations. Always pass grade and subject filters."
    ),
)


@mcp.tool()
def search_textbook(
    query: str,
    grade: int = 12,
    subject: str = "Physics",
    top_k: int = 5,
    mode: str = "hybrid",
) -> dict:
    """
    Search textbook passages by semantic/hybrid retrieval.

    Args:
        query: Student question or search string (max 1200 characters).
        grade: Class filter, 11 or 12.
        subject: Physics, Chemistry, or Maths.
        top_k: Number of passages to return (1-20).
        mode: dense, hybrid, or rerank.
    """
    try:
        return search_textbook_tool(
            query=query,
            grade=grade,
            subject=subject,
            top_k=top_k,
            mode=mode,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("search_textbook failed")
        return {"error": str(exc), "results": []}


@mcp.tool()
def answer_with_citations(
    query: str,
    grade: int = 12,
    subject: str = "Physics",
    curriculum: str = "CBSE",
    top_k: int = 6,
    mode: str = "rerank",
) -> dict:
    """
    Answer a textbook question and return supporting citations.

    Args:
        query: Student question (max 1200 characters).
        grade: Class filter, 11 or 12.
        subject: Physics, Chemistry, or Maths.
        curriculum: CBSE, JEE_Main, or JEE_Advanced (prompt depth only).
        top_k: Number of passages to retrieve (1-12).
        mode: dense, hybrid, or rerank.
    """
    try:
        return answer_with_citations_tool(
            query=query,
            grade=grade,
            subject=subject,
            curriculum=curriculum,
            top_k=top_k,
            mode=mode,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("answer_with_citations failed")
        return {"error": str(exc), "citations": []}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
