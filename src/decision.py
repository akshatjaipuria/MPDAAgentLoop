from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

# Dynamically include the parent directory to import the LLM Gateway client
_parent_dir = str(Path(__file__).resolve().parent.parent.parent)
if _parent_dir not in sys.path:
    sys.path.append(_parent_dir)

from llm_gatewayV3.client import LLM

from src.schemas import DecisionOutput, Goal, MemoryItem, ToolCall
from src.logs import log_decision_next_step

logger = logging.getLogger(__name__)


@log_decision_next_step
def next_step(
    goal: Goal,
    hits: list[MemoryItem],
    attached: list[tuple[str, bytes]],
    history: list[dict[str, Any]],
    mcp_tools: list[dict[str, Any]],
) -> DecisionOutput:
    """
    Decision action-selection role. Invoked once per iteration when there is an unfinished goal.
    Evaluates the goal, memory hits, history, and attached artifacts, and selects either a single ToolCall
    or returns a final substantive plain-text answer.
    Routes via auto_route="decision" for capability-aware gateway classification.
    """
    # 1. Format attached artifact bytes for prompt inclusion
    attached_text = ""
    for art_id, raw_bytes in attached:
        try:
            content = raw_bytes.decode("utf-8", errors="replace")
        except Exception:
            content = "<binary blob>"
        attached_text += f"--- Artifact ID: {art_id} ---\n{content}\n\n"

    # 2. Construct rigorous system instructions
    system_prompt = (
        "You are Decision, the action-selection role of an agentic loop.\n"
        "Your responsibility is to examine the current Goal, Memory Hits, Execution History, and Attached Artifacts, "
        "and choose the next step to satisfy the current Goal.\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "1. Respond with exactly one of two outputs: either call a single tool from the available tools, OR provide a final plain-text answer. Do not do both. Do not narrate or explain.\n"
        "2. Goal Focus Rule: Act strictly on the Current Goal's exact parameters (dates, names, quantities). Do not substitute them with values from Memory Hits or History and do not take goals from memory hits or previous iterations. Stick to the Current Goal.\n"
        "3. Temporal Alignment Rule: If the current Goal or User Query contains relative temporal expressions (such as 'this weekend', 'tomorrow', 'yesterday', 'next week') and you do not already have the current simulated system date/time in your Memory Hits, you must first resolve the current date and time using the available tools. Do not guess, estimate, or assume the current date or year.\n"
        "4. Efficiency & Sufficiency Rule: For information-retrieval goals, if Memory Hits already contain the needed facts, answer immediately. This does NOT apply to side-effect goals (create, update, delete) — those always require a tool call.\n"
        "5. Error Handling & Alternation Rule: If a tool call in the Execution History failed, returned an error, or returned unhelpful/empty results, DO NOT call the same tool again with similar arguments. Either select an alternative tool or formulate your final answer directly using the available memory hits.\n"
        "6. Agent Self-Reliance Rule: You are an autonomous agent. When a goal asks you to search, find, extract, or analyze details, you MUST locate the answers using the available tools or existing memory hits. You must NEVER ask the user to provide the data, choose for you, or perform your task. If search results are partial, make reasonable, helpful, and fact-based selections yourself to satisfy the goal.\n"
        "7. Pragmatic Fallback Rule: You must search for specific target parameters first. However, if your tools return only general context, averages, or typical ranges instead of the hyper-specific detail, treat that general context as the best available data. Do not run redundant query refinements; make your decision using the available trends.\n"
        "8. Artifact Handles Rule: Strings like 'art:...' or incremental IDs ('1', '2', ...) are internal artifact handles. MCP tools accept real file paths or URLs as arguments, NOT artifact handles. If a goal requires the content of an artifact, read it under the ATTACHED ARTIFACTS section below. Do not pass artifact handles to tools like read_file or fetch_url.\n"
        "9. Substantive Answers Rule: If a goal asks for a complex extraction, comparison, summary, or list, your answer MUST be substantive and detailed. However, for simple factual questions (such as 'When is X's birthday?', 'What is the time?'), do NOT write unnecessary fluff or filler to make the answer longer. Keep simple factual answers direct, precise, and as concise as possible (even if it is only one sentence)."
    )

    # 3. Construct contextual user prompt
    hits_summary = [
        {
            "id": h.id,
            "kind": h.kind,
            "descriptor": h.descriptor,
            "value": h.value,
        }
        for h in hits
    ]

    user_prompt = (
        f"Current Goal: {goal.text}\n\n"
        f"Memory Hits:\n{json.dumps(hits_summary, indent=2)}\n\n"
        f"Execution History:\n{json.dumps(history, indent=2)}\n\n"
        f"ATTACHED ARTIFACTS:\n{attached_text if attached_text else 'None'}"
    )

    try:
        resp = LLM().chat(
            prompt=user_prompt,
            system=system_prompt,
            provider="g",
            tools=mcp_tools,
            tool_choice="auto",
            auto_route="decision",
        )

        # 4. Parse gateway response into canonical DecisionOutput
        tool_calls = resp.get("tool_calls", [])
        if tool_calls:
            tc_data = tool_calls[0]
            tc = ToolCall(
                name=tc_data["name"], arguments=tc_data.get("arguments", {})
            )
            return DecisionOutput(answer=None, tool_call=tc)

        text = resp.get("text", "").strip()
        if not text:
            text = "Goal completed successfully."
        return DecisionOutput(answer=text, tool_call=None)

    except Exception as e:
        logger.warning(
            "Decision LLM call failed (%s). Returning defensive fallback answer.",
            e,
        )
        return DecisionOutput(
            answer="Execution paused due to gateway unavailability.",
            tool_call=None,
        )
