from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

# Dynamically include the parent directory to import the LLM Gateway client
_parent_dir = str(Path(__file__).resolve().parent.parent.parent)
if _parent_dir not in sys.path:
    sys.path.append(_parent_dir)

from llm_gatewayV3.client import LLM

from src.schemas import MemoryItem, ToolCall

logger = logging.getLogger(__name__)

MEMORY_PATH = Path(__file__).parent / "state" / "memory.json"
_lock = threading.Lock()

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "and", "or", "in", "on",
    "at", "to", "for", "with", "by", "of", "this", "that", "it", "from",
    "as", "be", "have", "has", "what", "where", "when", "who", "why", "how"
}

# =====================================================================
# Internal Schemas for LLM Structured Output
# =====================================================================

class _ScoredCandidate(BaseModel):
    id: str
    score: int = Field(..., ge=0, le=10, description="Relevance score from 0 to 10")


class _RelevanceResponse(BaseModel):
    scores: list[_ScoredCandidate]


class _ExtractedPayload(BaseModel):
    has_durable_content: bool = Field(
        ...,
        description="True if the text contains a durable fact, preference, or scratchpad note of long-term value. False if it is just a transient task command, question, or instruction with no new facts/preferences to commit to long-term memory.",
    )
    kind: Literal["fact", "preference", "tool_outcome", "scratchpad"] | None = Field(default=None)
    keywords: list[str] = Field(default_factory=list, description="Key terms for indexing")
    descriptor: str = Field(default="", description="One-line human-readable summary")
    value: dict[str, Any] = Field(default_factory=dict, description="Structured attributes payload")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

# =====================================================================
# Private Helper Utilities
# =====================================================================

def _tokenize(text: str, ignore_stopwords: bool = True) -> set[str]:
    """Extract normalized lowercase alphanumeric tokens from text."""
    tokens = {w.lower() for w in re.findall(r'\w+', text)}
    if ignore_stopwords:
        tokens -= STOPWORDS
    return tokens


def _load() -> list[MemoryItem]:
    """Thread-safe load of memory items from the JSON store."""
    with _lock:
        if not MEMORY_PATH.exists():
            return []
        try:
            content = MEMORY_PATH.read_text(encoding="utf-8").strip()
            if not content:
                return []
            return [MemoryItem.model_validate(item) for item in json.loads(content)]
        except Exception as e:
            logger.warning("Failed to parse memory store (%s). Returning empty list.", e)
            return []


def _save(items: list[MemoryItem]) -> None:
    """Thread-safe atomic-like write to the JSON store."""
    with _lock:
        MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = [item.model_dump(mode="json") for item in items]
        MEMORY_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

# =====================================================================
# Public Memory API
# =====================================================================

from src.logs import log_memory_read, log_memory_remember, log_memory_record_outcome, log_memory_filter, log_memory_relevant


@log_memory_read
def read(query: str, history: list[dict[str, Any]], kinds: list[str] | None = None, top_k: int = 8) -> list[MemoryItem]:
    """
    Perform fast keyword overlap scoring against query and recent history tokens.
    Executes entirely in-memory without LLM calls.
    """
    items = _load()
    if not items:
        return []

    # Combine query tokens with context from the last 3 history turns
    history_context = " ".join(str(turn) for turn in history[-3:]) if history else ""
    search_tokens = _tokenize(query) | _tokenize(history_context)

    scored: list[tuple[float, MemoryItem]] = []
    for item in items:
        if kinds and item.kind not in kinds:
            continue

        # Index item keywords and descriptor
        item_tokens = _tokenize(item.descriptor)
        for kw in item.keywords:
            item_tokens |= _tokenize(kw, ignore_stopwords=False)

        overlap = len(search_tokens & item_tokens)
        if overlap > 0:
            # Use confidence as a deterministic tie-breaker
            score = overlap + (item.confidence * 0.1)
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


@log_memory_filter
def filter(kinds: list[str] | None = None, goal_id: str | None = None, recent: int | None = None) -> list[MemoryItem]:
    """Retrieve memory items matching exact structural criteria, sorted by recency."""
    items = _load()
    filtered = [
        item for item in items
        if (not kinds or item.kind in kinds) and (not goal_id or item.goal_id == goal_id)
    ]
    filtered.sort(key=lambda x: x.created_at, reverse=True)
    return filtered[:recent] if recent is not None else filtered


@log_memory_relevant
def relevant(query: str, kinds: list[str] | None = None, top_k: int = 5) -> list[MemoryItem]:
    """
    Use the gateway router pool to score candidate relevance when keyword search is insufficient.
    Routes via auto_route="memory".
    """
    candidates = filter(kinds=kinds)
    if not candidates or len(candidates) <= top_k:
        return candidates

    payload = [
        {"id": item.id, "kind": item.kind, "descriptor": item.descriptor, "keywords": item.keywords}
        for item in candidates
    ]
    prompt = (
        f"Evaluate the relevance of each memory item to the query: '{query}'.\n"
        f"Assign a score from 0 (irrelevant) to 10 (highly relevant).\n"
        f"Candidates:\n{json.dumps(payload, indent=2)}"
    )

    try:
        resp = LLM().chat(
            prompt=prompt,
            auto_route="memory",
            response_format={"type": "json_schema", "schema": _RelevanceResponse.model_json_schema()},
        )
        parsed = resp.get("parsed")
        if not parsed:
            return candidates[:top_k]

        scoring_data = _RelevanceResponse.model_validate(parsed)
        score_map = {s.id: s.score for s in scoring_data.scores}

        # Filter and sort candidates with non-zero relevance scores
        scored = [(score_map.get(item.id, 0), item) for item in candidates if score_map.get(item.id, 0) > 0]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    except Exception as e:
        logger.warning("LLM relevance scoring failed (%s). Falling back to recency ranking.", e)
        return candidates[:top_k]


@log_memory_remember
def remember(raw_text: str, source: str, run_id: str, goal_id: str | None = None) -> MemoryItem:
    """
    Classify and extract structured memory attributes from ambiguous text using Gemini.
    Persists the extracted item to the durable store.
    """
    prompt = (
        f"You are an advanced memory extractor and classifier.\n"
        f"Analyze the user's raw text to extract long-term structured memory attributes.\n\n"
        f"Raw Text: '{raw_text}'\n"
        f"Source: '{source}'\n\n"
        f"CRITICAL OBLIGATIONS:\n"
        f"1. Separate durable memory content from run-time instructions:\n"
        f"   - Extract ONLY the clean, underlying facts, preferences, or scratchpad content.\n"
        f"   - STRICTLY STRIP AWAY and omit any task-specific execution commands, formatting instructions, or run-time requests (such as 'Remember that...', 'give me a calendar reminder for...', 'make a note', 'search on Wikipedia'). These represent run instructions for the agent loop, not durable long-term memory content.\n"
        f"2. Determine if there is durable long-term memory content:\n"
        f"   - Identify if the raw text actually contains a durable fact, preference, or working scratchpad note of long-term value. If it is just a transient request, question, or instruction with no durable content to preserve, explicitly classify it as having no durable content.\n"
        f"3. Classify the kind using these strict definitions:\n"
        f"   - 'fact': A durable observed truth. Example: \"John's office is HSR Layout, Bangalore.\"\n"
        f"   - 'preference': A user-stated or inferred preference. Example: \"User prefers morning meetings.\"\n"
        f"   - 'scratchpad': A run-scoped working note (e.g. intermediate planner state during the current run).\n"
        f"4. Create a highly concise, consolidated 1-line 'descriptor' containing ONLY the clean extracted memory statement (e.g., \"Mom's birthday is May 15, 2026.\").\n"
        f"5. Index only key terms/entities in 'keywords' for fast lookup (e.g., ['mom', 'birthday', 'May 15', '2026'])."
    )

    try:
        resp = LLM().chat(
            prompt=prompt,
            provider="g",  # Pinned to Gemini as requested
            auto_route="memory",
            response_format={"type": "json_schema", "schema": _ExtractedPayload.model_json_schema()},
        )
        parsed = resp.get("parsed")
        if not parsed:
            raise ValueError("Empty parsed response from LLM gateway.")

        extracted = _ExtractedPayload.model_validate(parsed)
        if not extracted.has_durable_content:
            return None

        kind = extracted.kind
        keywords = extracted.keywords
        descriptor = extracted.descriptor
        value = extracted.value
        confidence = extracted.confidence

    except Exception as e:
        logger.warning("LLM memory extraction failed (%s). Using fallback parsing.", e)
        kind = "fact"
        keywords = list(_tokenize(raw_text))[:5]
        descriptor = raw_text[:100]
        value = {"text": raw_text}
        confidence = 0.8

    item = MemoryItem(
        id=f"mem:{uuid.uuid4().hex[:8]}",
        kind=kind,
        keywords=keywords,
        descriptor=descriptor,
        value=value,
        artifact_id=None,
        source=source,
        run_id=run_id,
        goal_id=goal_id,
        confidence=confidence,
        created_at=datetime.now(),
    )

    items = _load()
    items.append(item)
    _save(items)
    return item


@log_memory_record_outcome
def record_outcome(tool_call: ToolCall, result_text: str, artifact_id: str | None, run_id: str, goal_id: str | None = None) -> MemoryItem:
    """Record the outcome of an MCP tool dispatch as an episodic memory item."""
    # Build keyword index from tool name and argument values
    keywords = {tool_call.name}
    for arg_val in tool_call.arguments.values():
        if isinstance(arg_val, str):
            keywords |= {w for w in _tokenize(arg_val) if len(w) > 2}
        else:
            keywords.add(str(arg_val))

    summary = result_text[:100]
    descriptor = f"Tool {tool_call.name} outcome: {summary}..." if len(result_text) > 100 else f"Tool {tool_call.name} outcome: {summary}"

    item = MemoryItem(
        id=f"mem:{uuid.uuid4().hex[:8]}",
        kind="tool_outcome",
        keywords=sorted(keywords),
        descriptor=descriptor,
        value={"tool_name": tool_call.name, "arguments": tool_call.arguments, "result_summary": result_text},
        artifact_id=artifact_id,
        source="mcp_tool",
        run_id=run_id,
        goal_id=goal_id,
        confidence=1.0,
        created_at=datetime.now(),
    )

    items = _load()
    items.append(item)
    _save(items)
    return item


def clear() -> None:
    """Reset the durable memory store."""
    with _lock:
        if MEMORY_PATH.exists():
            MEMORY_PATH.write_text("[]", encoding="utf-8")
