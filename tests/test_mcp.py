"""The MCP server starts and exposes check_audio; bad input comes back as a tool error, not a crash."""
import asyncio
import os
import sys

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_mcp_lists_check_audio_and_rejects_bad_input():
    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "pehchaan.mcp_server"],
                                       cwd=ROOT, env=dict(os.environ))
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = [t.name for t in (await s.list_tools()).tools]
                bad = await s.call_tool("check_audio", {})
                missing = await s.call_tool("check_audio", {"path": "/no/such/file.wav"})
                return names, bad, missing

    def is_error(res):  # mcp 2.x: is_error, 1.x: isError
        return getattr(res, "is_error", getattr(res, "isError", None))

    names, bad, missing = asyncio.run(run())
    assert names == ["check_audio"]
    assert is_error(bad) and "exactly one" in bad.content[0].text
    assert is_error(missing)
