from __future__ import annotations

import contextlib
import logging
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

logger = logging.getLogger(__name__)


def ensure_gateway() -> None:
    """Verify that the LLM Gateway V3 is active and reachable on port 8101."""
    try:
        r = httpx.get("http://localhost:8101/v1/routers", timeout=3.0)
        r.raise_for_status()
    except Exception as e:
        raise RuntimeError(
            "LLM Gateway V3 is not reachable at http://localhost:8101. "
            "Please ensure the gateway service is running."
        ) from e


@contextlib.asynccontextmanager
async def mcp_session():
    """Manage an active MCP client session connected to the local stdio server."""
    server_script = Path(__file__).parent / "mcp_server.py"
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(server_script)],
        env=os.environ.copy(),
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


async def load_tools(session: ClientSession) -> list[Any]:
    """Retrieve available tools from the active MCP server session."""
    resp = await session.list_tools()
    return resp.tools


try:
    from schemas import ToolDef, _ARG_SCHEMAS
except ImportError:
    from .schemas import ToolDef, _ARG_SCHEMAS


def mcp_tools_for_decision(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    """
    Transform MCP tool definitions into the JSON schema format expected by the LLM Gateway.
    Uses explicit client-side Pydantic models (ToolDef & _ARG_SCHEMAS) to structurally validate and shape definitions.
    """
    tools_list = []
    for t in mcp_tools:
        schema = _ARG_SCHEMAS[t.name].model_json_schema() if t.name in _ARG_SCHEMAS else t.inputSchema
        
        # Structurally shape the envelope via Pydantic ToolDef
        tool_def = ToolDef(
            name=t.name,
            description=t.description or "",
            input_schema=schema or {"type": "object", "properties": {}},
        )
        tools_list.append(tool_def.model_dump())
    return tools_list


def final_answer_from(history: list[dict[str, Any]]) -> str:
    """Extract the terminal answer string from the execution history logs."""
    for turn in reversed(history):
        if turn.get("kind") == "answer":
            return turn["text"]
    # No explicit answer turns — synthesize from completed actions
    actions = [t for t in history if t.get("kind") == "action"]
    if actions:
        parts = [f"- {a['tool']}({a.get('arguments', {})})" for a in actions]
        return "All goals completed. Actions performed:\n" + "\n".join(parts)
    return "No final answer reached during execution."
