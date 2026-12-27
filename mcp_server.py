"""The agent's tools as an MCP server. MCP is a standard way to offer tools, so
any MCP app (this agent, Claude, VS Code...) can use them without extra code.
agent.py starts this file by itself. Apps talk to it over stdin and stdout, so
never print() here or in a tool: it would mix with the messages."""
from functools import partial, wraps

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from pdf_search import search_pdfs
from tools import get_weather, read_page, save_report, web_search

server = FastMCP("research-tools", log_level="WARNING")


def in_thread(tool):
    """Run a tool in a thread, so a slow one does not block the others."""
    @wraps(tool)  # keeps the name, type hints and docstring that the model reads
    async def run(*args, **kwargs):
        return await anyio.to_thread.run_sync(partial(tool, *args, **kwargs))
    return run


for tool in (search_pdfs, web_search, read_page, get_weather):
    server.add_tool(in_thread(tool), structured_output=False,
                    annotations=ToolAnnotations(readOnlyHint=True))
# This one writes files. The hints let other apps know they should ask first.
server.add_tool(in_thread(save_report), structured_output=False,
                annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))

if __name__ == "__main__":
    server.run()  # waits for an app to connect
