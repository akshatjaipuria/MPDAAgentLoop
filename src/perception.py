from __future__ import annotations

import json
import logging
import sys
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# Dynamically include the parent directory to import the LLM Gateway client
_parent_dir = str(Path(__file__).resolve().parent.parent.parent)
if _parent_dir not in sys.path:
    sys.path.append(_parent_dir)

from llm_gatewayV3.client import LLM

from src.schemas import Goal, MemoryItem, Observation

logger = logging.getLogger(__name__)

# =====================================================================
# Internal Schemas for LLM Structured Output (Preventing Hallucination)
# =====================================================================


class _PerceivedGoal(BaseModel):
    text: str = Field(..., description="Short imperative description of the goal")
    done: bool = Field(..., description="True if the run history contains an action satisfying this goal")
    artifact_index: int | None = Field(
        default=None,
        description="Integer index of the artifact to attach from memory hits, or None",
    )


class _PerceptionResponse(BaseModel):
    goals: list[_PerceivedGoal]


# =====================================================================
# Public Perception API
# =====================================================================


from src.logs import log_perception_observe


@log_perception_observe
def observe(
    query: str,
    hits: list[MemoryItem],
    history: list[dict[str, Any]],
    prior_goals: list[Goal],
    run_id: str,
) -> Observation:
    """
    Perception orchestrator role. Runs on every iteration of the agent loop.
    Decomposes the query into goals on first run, then maintains state, verifies goal completion against history,
    and attaches required artifact handles by mapping integer indices.
    Pinned to Gemini via provider="g" to ensure rigorous instruction following.
    """
    # 1. Prepare indexed artifact mapping from memory hits
    hits_summary: list[dict[str, Any]] = []
    artifact_map: dict[int, str] = {}
    idx = 0

    for hit in hits:
        hit_info = {
            "descriptor": hit.descriptor,
            "kind": hit.kind,
            "value": hit.value,
        }
        if hit.artifact_id:
            artifact_map[idx] = hit.artifact_id
            hit_info["artifact_index"] = idx
            idx += 1
        hits_summary.append(hit_info)

    # 2. Prepare prior goals summary
    prior_summary = [
        {
            "position": i,
            "text": g.text,
            "done": g.done,
            "attach_artifact_id": g.attach_artifact_id,
        }
        for i, g in enumerate(prior_goals)
    ]

    # 3. Construct rigorous orchestration prompt

    prompt = (
        f"You are Perception, the orchestrator of an agentic loop.\n"
        f"User Query: '{query}'\n\n"
        f"Memory Hits:\n{json.dumps(hits_summary, indent=2)}\n\n"
        f"Execution History:\n{json.dumps(history, indent=2)}\n\n"
        f"Prior Goals:\n{json.dumps(prior_summary, indent=2)}\n\n"
        f"Obligations:\n"
        f"1. If Prior Goals is empty, decompose the current User Query into one or more bounded goals (short imperative statements).\n"
        f"   - Query Fidelity Rule: Base your goals ONLY on the current User Query. DO NOT import or create goals for past requests, reminders, or actions found in Memory Hits. Memory Hits are solely for context, not task generation.\n"
        f"   - Context Preservation Rule: You MUST preserve all exact URLs, links, specific entities, names, dates, and specific parameters from the original User Query word-for-word inside their relevant decomposed goals (e.g., a target URL must be kept exactly as-is inside the retrieval goal, like 'Fetch [exact URL]'). However, to avoid redundancy, do not repeat the URL inside subsequent extraction or analysis goals that depend on it—refer to it generically as 'the fetched content' or 'the source'.\n"
        f"   - Action-Retrieval Distinction Rule: It is completely correct and expected to have a distinct, separate prerequisite goal for fetching or retrieving a source (e.g., 'Fetch [exact URL]'). This source-retrieval step should NOT be merged into the extraction step as a single goal.\n"
        f"   - Information Extraction Consolidation Rule: If the User Query requires extracting multiple different facts, answers, or details from that same retrieved source, you MUST consolidate all these extractions into a single unified goal (e.g. 'Identify [detail A], [detail B], and [detail C] from the source'). Never split extractions from the same source into separate sequential goals, as this leads to redundant loop iterations.\n"
        f"   - First-Run Open Rule: Every newly decomposed goal on this first iteration MUST be initialized with done: false. A goal is ONLY satisfied when the current run's Execution History contains a tool outcome or final answer resolving it. Do NOT pre-mark a goal as done simply because its required facts or details are present in Memory Hits; Memory Hits represent inputs for the decision engine, not active execution outcomes.\n"
        f"   - Prerequisite Artifact Caching Rule: As a single exception to the First-Run Open Rule, if a prerequisite goal is strictly to retrieve or fetch a raw source, but a successful outcome artifact for that exact source already exists in the Memory Hits from a previous run, you MUST initialize that specific retrieval goal as done: true. The subsequent extraction/analysis goals must still be initialized as done: false.\n"
        f"   - Goal Cardinality Rule: If the User Query asks you to act on a specific number of items (e.g., 'read the top 3 results', 'create two reminders', 'fetch the last two pages'), you MUST decompose that task into that exact number of distinct, sequential individual goals (e.g. one goal for each specific item, such as 'Read result 1', 'Read result 2', 'Read result 3'). Do not group plural or cardinal actions into a single goal.\n"
        f"2. If Prior Goals exists, preserve the exact goal list shape and text. For each goal, examine Execution History. Mark done: true if history contains an action/answer satisfying it. Once done, it remains done.\n"
        f"   - Extraction Satisfaction Rule: A goal whose intent is to produce information (find, list, summarize, compare, determine, etc.) is satisfied ONLY when the Execution History contains a {{\"kind\": \"answer\"}} entry that substantively addresses it. A tool call alone is necessary groundwork but does NOT mark such a goal done.\n"
        f"   - Prerequisite Artifact Attachment Rule: If a prior completed goal generated a successful outcome artifact (whether from a search, web fetch, file read, or any other tool), and the current open goal depends on or requires analyzing that prior goal's results, you MUST attach that generated artifact to the current open goal using its artifact_index. Never let the decision engine execute blind without its prerequisite artifacts.\n"
        f"3. For the first unfinished goal, decide if it needs raw bytes from an artifact in Memory Hits. If yes, set artifact_index to the matching integer artifact_index from Memory Hits.\n"
        f"4. Preserve goal order exactly. Do not reorder, insert, or drop goals."
    )

    try:
        resp = LLM().chat(
            prompt=prompt,
            provider="g",  # Pinned to Gemini as required
            auto_route="perception",
            response_format={
                "type": "json_schema",
                "schema": _PerceptionResponse.model_json_schema(),
            },
        )
        parsed = resp.get("parsed")
        if not parsed:
            raise ValueError("Empty parsed response from LLM gateway.")

        perception_data = _PerceptionResponse.model_validate(parsed)
        perceived_goals = perception_data.goals

        if not perceived_goals:
            raise ValueError("LLM returned an empty goal list.")

    except Exception as e:
        logger.warning(
            "Perception LLM call failed (%s). Using defensive fallback.", e
        )
        if prior_goals:
            return Observation(goals=prior_goals)
        # Fallback initial goal
        initial_goal = Goal(
            id=f"goal:{uuid.uuid4().hex[:8]}",
            text=query,
            done=False,
            attach_artifact_id=None,
        )
        return Observation(goals=[initial_goal])

    # 4. Reconcile perceived goals with positional identity and map artifact indices
    final_goals: list[Goal] = []
    for i, pg in enumerate(perceived_goals):
        # Maintain stable positional identity across iterations
        if i < len(prior_goals):
            goal_id = prior_goals[i].id
            # If it was already done, enforce monotonicity
            done = prior_goals[i].done or pg.done
        else:
            goal_id = f"goal:{uuid.uuid4().hex[:8]}"
            done = pg.done

        # Resolve integer artifact index back to canonical string handle
        attach_artifact_id = None
        if pg.artifact_index is not None and pg.artifact_index in artifact_map:
            attach_artifact_id = artifact_map[pg.artifact_index]

        final_goals.append(
            Goal(
                id=goal_id,
                text=pg.text,
                done=done,
                attach_artifact_id=attach_artifact_id,
            )
        )

    return Observation(goals=final_goals)
