from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from mcp.client.session import ClientSession

from src.schemas import ToolCall
from src import artifact
from src.logs import log_action_execute

logger = logging.getLogger(__name__)

ARTIFACT_THRESHOLD_BYTES = 4096


@log_action_execute
async def execute(
    session: ClientSession,
    tool_call: ToolCall,
) -> tuple[str, str | None]:
    """
    Action pure dispatch role. Invoked when Decision selects a ToolCall.
    Executes the tool via the live MCP session and handles large payload archiving in the Artifact store.
    """
    # 1. Handle Guard: Block calls attempting to pass artifact handles as paths/URLs
    for key, val in tool_call.arguments.items():
        if isinstance(val, str) and (val.startswith("art:") or val.isdigit()):
            err_msg = (
                f"Error: Argument '{key}' cannot be an artifact handle ('{val}'). "
                f"Artifact handles reference the internal store and are not valid file paths or URLs."
            )
            logger.warning("Refused tool execution: %s", err_msg)
            return err_msg, None

    # 2. Real MCP Dispatch
    try:
        result = await session.call_tool(tool_call.name, tool_call.arguments)
    except Exception as e:
        logger.error("MCP server execution failed for '%s': %s", tool_call.name, e)
        return f"Error executing {tool_call.name}: {e}", None

    # 3. Collapse result's content blocks into a single text string
    text_parts = []
    for block in result.content:
        if getattr(block, "type", None) == "text":
            text_parts.append(block.text)
        elif isinstance(block, dict) and block.get("type") == "text":
            text_parts.append(block.get("text", ""))
        else:
            text_parts.append(str(block))

    result_text = "\n".join(text_parts)

    # 4. Threshold Check: Write to artifact store if size > 4KB
    if len(result_text.encode("utf-8")) > ARTIFACT_THRESHOLD_BYTES:
        blob_bytes = result_text.encode("utf-8")
        art_id = artifact.put(
            blob=blob_bytes,
            content_type="text/plain",
            source=tool_call.name,
            descriptor=f"Payload from {tool_call.name}",
        )
        size_bytes = len(blob_bytes)
        descriptor = f"[artifact {art_id}, {size_bytes} bytes] preview: {result_text[:100]}..."
        return descriptor, art_id

    return result_text, None
