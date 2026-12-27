"""Tests use a scripted fake model, so they are free and need no API key."""
import asyncio

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.shared.memory import create_connected_server_and_client_session

import tools
from agent import SERVER, build_agent, chat
from mcp_server import server


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def save_with(decision):
    """Ask a fake agent to save a report, using the real MCP server in memory."""
    call = {"name": "save_report", "args": {"title": "My Report!", "markdown": "# Hi"}, "id": "1"}
    model = FakeModel(messages=iter([AIMessage("", tool_calls=[call]), AIMessage("Done")]))

    async def run():
        async with create_connected_server_and_client_session(server) as session:
            agent = build_agent(model, await load_mcp_tools(session))
            return await chat(agent, "save it", CONFIG, lambda action: decision)
    return asyncio.run(run())


CONFIG = {"configurable": {"thread_id": "t"}}


def test_approved_report_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "REPORTS", tmp_path)
    assert save_with({"type": "approve"}) == "Done"
    assert (tmp_path / "my-report.md").read_text() == "# Hi"


def test_rejected_report_is_not_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "REPORTS", tmp_path)
    save_with({"type": "reject", "message": "no"})
    assert not list(tmp_path.iterdir())


def test_private_addresses_are_blocked():
    for url in ("http://127.0.0.1/", "http://192.168.1.1", "http://169.254.169.254/", "file:///etc/passwd"):
        assert tools.read_page(url).startswith("Blocked")


def test_server_starts_and_offers_the_tools():
    async def run():
        async with MultiServerMCPClient({"tools": SERVER}).session("tools") as session:
            found = {t.name: t for t in (await session.list_tools()).tools}
            result = await session.call_tool("read_page", {"url": "http://127.0.0.1/"})
            return found, result.content[0].text
    found, text = asyncio.run(run())
    assert set(found) == {"search_pdfs", "web_search", "read_page", "get_weather", "save_report"}
    assert found["search_pdfs"].description.startswith("Search the user's own PDF files")
    assert list(found["save_report"].inputSchema["properties"]) == ["title", "markdown"]
    assert [n for n, t in found.items() if not t.annotations.readOnlyHint] == ["save_report"]
    assert text.startswith("Blocked")
