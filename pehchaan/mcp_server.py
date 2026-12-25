"""Pehchaan MCP server: `check_audio` (voice). The face module's `check_image` joins it on merge.

Run (stdio):  python -m pehchaan.mcp_server
"""
from __future__ import annotations

import base64
from pathlib import Path

try:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
    from mcp.server.fastmcp.exceptions import ToolError

mcp = _Server("pehchaan")


@mcp.tool()
def check_audio(path: str | None = None, audio_base64: str | None = None) -> dict:
    """Screen a voice recording for signs of AI generation (cloned or synthetic speech).

    Give either a local file path (WAV, MP3, OGG/Opus, M4A, FLAC) or the file's bytes as base64.
    Returns score (calibrated probability of synthetic speech), label, fixed statement,
    per-segment scores with timestamps, SHA-256 of the file and model version.
    The result is a screening result, not proof.
    """
    from .voice.infer import get_detector
    if bool(path) == bool(audio_base64):
        raise ToolError("give exactly one of path or audio_base64")
    try:
        data = Path(path).read_bytes() if path else base64.b64decode(audio_base64, validate=True)
    except (OSError, ValueError) as e:
        raise ToolError(f"could not read the audio: {e}") from e
    try:
        return get_detector().check(data)
    except ValueError as e:  # undecodable or empty audio
        raise ToolError(str(e)) from e


if __name__ == "__main__":
    mcp.run()
