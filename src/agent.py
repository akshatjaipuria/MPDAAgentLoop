from __future__ import annotations

import sys
import uuid
from typing import Any

import json
from src import action, artifact, decision, logs, memory, perception
from src.schemas import Goal
from src.utils import ensure_gateway, final_answer_from, load_tools, mcp_session, mcp_tools_for_decision

MAX_ITERATIONS = 15


async def run(query: str) -> str:
    ensure_gateway()
    run_id = uuid.uuid4().hex[:8]
    logs.start_run(run_id, query)

    history: list[dict[str, Any]] = []
    prior_goals: list[Goal] = []

    # Durable memory: classify the user's query so facts/preferences
    # in it survive into future runs.
    memory.remember(query, source="user_query", run_id=run_id)

    async with mcp_session() as session:
        mcp_tools = await load_tools(session)
        tools = mcp_tools_for_decision(mcp_tools)

        for it in range(1, MAX_ITERATIONS + 1):
            print(f"\n─── iter {it} ───")
            hits = memory.read(query, history)
            obs = perception.observe(query, hits, history, prior_goals, run_id)
            prior_goals = obs.goals
            if obs.all_done:
                break

            goal = obs.next_unfinished()
            attached = []
            if goal.attach_artifact_id and artifact.exists(goal.attach_artifact_id):
                raw_bytes = artifact.get_bytes(goal.attach_artifact_id)
                attached.append((goal.attach_artifact_id, raw_bytes))
                attach_msg = f"[attach]        {goal.attach_artifact_id} ({len(raw_bytes)} bytes)"
                logs.log_event(
                    "attach",
                    {"artifact_id": goal.attach_artifact_id, "size_bytes": len(raw_bytes)},
                    terminal_msg=attach_msg
                )

            out = decision.next_step(goal, hits, attached, history, tools)

            if out.is_answer:
                history.append({"iter": it, "kind": "answer", "goal_id": goal.id, "text": out.answer})
                continue

            result_text, art_id = await action.execute(session, out.tool_call)
            memory.record_outcome(
                tool_call=out.tool_call,
                result_text=result_text,
                artifact_id=art_id,
                run_id=run_id,
                goal_id=goal.id,
            )
            history.append({
                "iter": it, "kind": "action",
                "goal_id": goal.id, "tool": out.tool_call.name,
                "arguments": out.tool_call.arguments,
                "result_descriptor": result_text[:300],
                "artifact_id": art_id,
            })

    final_ans = final_answer_from(history)
    final_msg = f"\nFINAL: {final_ans}"
    logs.log_event("loop", {"final_answer": final_ans}, terminal_msg=final_msg)
    logs.finish_run(final_ans)
    return final_ans


async def main() -> None:
    """CLI entrypoint for interactive agent execution."""
    print("=" * 70)
    print("Memeory, Perception, Decision & Action Agent")
    print("=" * 70)

    try:
        query = input("Enter your query: ").strip()
        if not query:
            print("Query cannot be empty. Exiting.")
            return

        print("\nInitializing agent and tools...")
        await run(query)
    except KeyboardInterrupt:
        print("\nExecution cancelled by user.")
    except Exception as e:
        print(f"\nExecution failed: {e}")
    print("=" * 70)


if __name__ == "__main__":
    import asyncio
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass