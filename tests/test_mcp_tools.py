"""MCP tool tests with mocked retrieval and generation."""

from mcp_tools import answer_with_citations_tool, search_textbook_tool
from retrieval.types import SearchHit


def _fake_hits(*_args, **_kwargs):
    return [
        SearchHit(
            chunk_id="p11-newton2",
            text="Newton's second law states that the net force equals the rate of change of momentum. F = ma.",
            metadata={
                "source_file": "keph104.pdf",
                "chapter": "Laws of Motion",
                "page_number": 68,
                "grade_level": 11,
                "subject": "Physics",
                "curriculum": "CBSE",
                "section_heading": "Newton's second law",
            },
            score=0.88,
        )
    ]


def test_search_textbook_returns_citations_and_filters():
    captured = {}

    def fake_search(query, **kwargs):
        captured["query"] = query
        captured.update(kwargs)
        return _fake_hits()

    result = search_textbook_tool(
        "What is Newton's second law?",
        grade=11,
        subject="physics",
        top_k=3,
        mode="hybrid",
        search_fn=fake_search,
    )
    assert captured["grade"] == 11
    assert captured["subject"] == "Physics"
    assert result["count"] == 1
    assert result["results"][0]["citation"]["chapter"] == "Laws of Motion"
    assert result["results"][0]["chunk_id"] == "p11-newton2"


def test_search_rejects_overlong_query():
    try:
        search_textbook_tool("x" * 1201, search_fn=_fake_hits)
        raised = False
    except ValueError as exc:
        raised = True
        assert "1200" in str(exc)
    assert raised


def test_answer_with_citations_uses_mocked_generator():
    def fake_generate(question, chunks, curriculum):
        assert "Newton" in question
        assert chunks[0]["id"] == "p11-newton2"
        assert curriculum == "JEE_Main"
        return "F = ma, as stated in the cited passage."

    result = answer_with_citations_tool(
        "State Newton's second law.",
        grade=11,
        subject="Physics",
        curriculum="JEE_Main",
        search_fn=_fake_hits,
        generate_fn=fake_generate,
    )
    assert result["generation"] == "llm"
    assert "F = ma" in result["answer"]
    assert result["citations"][0]["chunk_id"] == "p11-newton2"
    assert result["citations"][0]["page_number"] == 68


def test_answer_falls_back_without_sarvam_key(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    result = answer_with_citations_tool(
        "State Newton's second law.",
        grade=11,
        subject="Physics",
        search_fn=_fake_hits,
    )
    assert result["generation"] == "extractive_fallback"
    assert "extractive fallback" in result["answer"].lower()
    assert result["citations"]
