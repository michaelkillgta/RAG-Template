"""MCP server wiring tests that do not start stdio transport."""

import mcp_server


def test_mcp_server_exposes_required_tools():
    tools = mcp_server.mcp._tool_manager.list_tools()
    names = {tool.name for tool in tools}
    assert "search_textbook" in names
    assert "answer_with_citations" in names
