from __future__ import annotations

import functools
import json
import logging
import re
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

RUNS_DIR = Path(__file__).parent / "runs"
_lock = threading.Lock()


class RunLogger:
    """
    Centralized logging utility for the agent loop.
    Manages both terminal formatting (user-facing) and structured JSON run traces (debugging).
    Derives a clean log filename from the user's query.
    """
    _instance: RunLogger | None = None

    def __new__(cls) -> RunLogger:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self.run_id: str = ""
        self.query: str = ""
        self.log_path: Path | None = None
        self.data: dict[str, Any] = {}
        self._initialized = True

    def start_run(self, run_id: str, query: str) -> None:
        with _lock:
            self.run_id = run_id
            self.query = query
            # Derive clean filename from query words
            clean_query = "_".join(w.lower() for w in re.findall(r'\w+', query)[:5])
            if not clean_query:
                clean_query = "run"
            filename = f"{clean_query}_{run_id}.json"
            self.log_path = RUNS_DIR / filename

            self.data = {
                "run_id": run_id,
                "query": query,
                "start_time": datetime.now().isoformat(),
                "events": [],
                "end_time": None,
                "final_answer": None,
                "status": "running",
            }
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            self._flush()

    def _flush(self) -> None:
        if self.log_path:
            try:
                self.log_path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
            except OSError as e:
                logger.warning("Failed to flush run log to %s (%s)", self.log_path, e)

    def log_event(self, role: str, event_data: dict[str, Any], terminal_msg: str | None = None) -> None:
        with _lock:
            if terminal_msg:
                print(terminal_msg)
            if not self.log_path:
                return
            self.data["events"].append({
                "timestamp": datetime.now().isoformat(),
                "role": role,
                "data": event_data,
            })
            self._flush()

    def finish_run(self, final_answer: str, status: str = "completed") -> None:
        with _lock:
            if not self.log_path:
                return
            self.data["end_time"] = datetime.now().isoformat()
            self.data["final_answer"] = final_answer
            self.data["status"] = status
            self._flush()


_logger_instance = RunLogger()


def start_run(run_id: str, query: str) -> None:
    _logger_instance.start_run(run_id, query)


def log_event(role: str, event_data: dict[str, Any], terminal_msg: str | None = None) -> None:
    _logger_instance.log_event(role, event_data, terminal_msg)


def finish_run(final_answer: str, status: str = "completed") -> None:
    _logger_instance.finish_run(final_answer, status)


# =====================================================================
# Declarative Logging Decorators (Pure Separation of Concerns)
# =====================================================================


def log_memory_remember(func: Callable) -> Callable:
    """Decorator to cleanly log memory.remember execution and terminal output."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        item = func(*args, **kwargs)
        if item is None:
            log_event(
                "memory_write",
                {"action": "remember", "item_id": None, "status": "no_durable_content_skipped"},
                terminal_msg="[memory.remember]  no long-term durable content extracted (memory write skipped)",
            )
            return None

        msg = (
            f"[memory.remember]  classified \"{item.descriptor}\" as {item.kind}\n"
            f"                   keywords: {json.dumps(item.keywords)}"
        )
        log_event(
            "memory_write",
            {
                "action": "remember",
                "item_id": item.id,
                "kind": item.kind,
                "descriptor": item.descriptor,
                "keywords": item.keywords
            },
            terminal_msg=msg
        )
        return item
    return wrapper


def log_memory_record_outcome(func: Callable) -> Callable:
    """Decorator to cleanly log memory.record_outcome execution and terminal output."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        item = func(*args, **kwargs)
        tc = kwargs.get("tool_call") or (args[0] if args else None)
        tc_name = tc.name if tc else "unknown"
        msg = (
            f"[memory.record_outcome]  outcome recorded for tool {tc_name}\n"
            f"                        keywords: {json.dumps(item.keywords)}"
        )
        log_event(
            "memory_write",
            {
                "action": "record_outcome",
                "item_id": item.id,
                "kind": item.kind,
                "descriptor": item.descriptor,
                "keywords": item.keywords
            },
            terminal_msg=msg
        )
        return item
    return wrapper


def log_memory_read(func: Callable) -> Callable:
    """Decorator to cleanly log memory.read execution and terminal output."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        hits = func(*args, **kwargs)
        hits_msg = f"[memory.read]   {len(hits)} hits"
        log_event(
            "memory",
            {
                "hits_count": len(hits),
                "hits": [{"id": h.id, "kind": h.kind, "descriptor": h.descriptor} for h in hits],
            },
            terminal_msg=hits_msg,
        )
        return hits
    return wrapper


def log_memory_filter(func: Callable) -> Callable:
    """Decorator to cleanly log memory.filter execution and terminal output."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        items = func(*args, **kwargs)
        kinds = kwargs.get("kinds") or (args[0] if args else None)
        goal_id = kwargs.get("goal_id") or (args[1] if len(args) > 1 else None)
        msg = f"[memory.filter] filter matched {len(items)} hits (kinds={kinds}, goal_id={goal_id})"
        log_event(
            "memory",
            {
                "action": "filter",
                "hits_count": len(items),
                "hits": [{"id": h.id, "kind": h.kind, "descriptor": h.descriptor} for h in items],
            },
            terminal_msg=msg,
        )
        return items
    return wrapper


def log_memory_relevant(func: Callable) -> Callable:
    """Decorator to cleanly log memory.relevant execution and terminal output."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        items = func(*args, **kwargs)
        query = args[0] if args else kwargs.get("query", "")
        msg = f"[memory.relevant] LLM-scored {len(items)} hits relevant to query: \"{query}\""
        log_event(
            "memory",
            {
                "action": "relevant",
                "query": query,
                "hits_count": len(items),
                "hits": [{"id": h.id, "kind": h.kind, "descriptor": h.descriptor} for h in items],
            },
            terminal_msg=msg,
        )
        return items
    return wrapper


def log_perception_observe(func: Callable) -> Callable:
    """Decorator to cleanly log perception.observe execution and terminal output."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        obs = func(*args, **kwargs)
        goals_log = []
        for g in obs.goals:
            status_str = "[done]" if g.done else "[open]"
            print(f"[perception]    {status_str} {g.text}")
            if not g.done and g.attach_artifact_id:
                print(f"                  attach={g.attach_artifact_id}")
            goals_log.append(
                {"id": g.id, "text": g.text, "done": g.done, "attach_artifact_id": g.attach_artifact_id}
            )

        log_event("perception", {"goals": goals_log})
        if all(g.done for g in obs.goals):
            done_msg = f"\n[done] all {len(obs.goals)} goals satisfied"
            log_event("loop", {"status": "all_goals_satisfied"}, terminal_msg=done_msg)
        return obs
    return wrapper


def log_decision_next_step(func: Callable) -> Callable:
    """Decorator to cleanly log decision.next_step execution and terminal output."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        out = func(*args, **kwargs)
        goal = kwargs.get("goal") or (args[0] if args else None)
        goal_id = goal.id if goal else "unknown"

        if out.is_answer:
            ans_preview = f"{out.answer[:120]}..." if len(out.answer) > 120 else out.answer
            dec_msg = f"[decision]      ANSWER: {ans_preview}"
            log_event(
                "decision",
                {"is_answer": True, "answer": out.answer, "goal_id": goal_id},
                terminal_msg=dec_msg,
            )
        else:
            tc = out.tool_call
            tc_args_str = json.dumps(tc.arguments) if tc else "{}"
            tc_name = tc.name if tc else "unknown"
            dec_msg = f"[decision]      TOOL_CALL: {tc_name}({tc_args_str})"
            log_event(
                "decision",
                {
                    "is_answer": False,
                    "tool_call": {"name": tc_name, "arguments": tc.arguments if tc else {}},
                    "goal_id": goal_id,
                },
                terminal_msg=dec_msg,
            )
        return out
    return wrapper


def log_action_execute(func: Callable) -> Callable:
    """Decorator to cleanly log action.execute execution and terminal output."""
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        tc = kwargs.get("tool_call") or (args[1] if len(args) > 1 else None)
        tc_name = tc.name if tc else "unknown"

        result_text, art_id = await func(*args, **kwargs)

        if art_id:
            from src.artifact import get_meta
            meta = get_meta(art_id)
            size_bytes = meta.size_bytes
            act_msg = f"[action]        → [artifact {art_id}, {size_bytes} bytes] preview: {result_text[:60]}..."
        else:
            act_msg = f"[action]        → preview: {result_text[:100]}..."

        log_event(
            "action",
            {
                "tool_name": tc_name,
                "result_preview": result_text[:300],
                "artifact_id": art_id,
            },
            terminal_msg=act_msg,
        )
        return result_text, art_id
    return wrapper
