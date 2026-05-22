from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class MemoryItem(BaseModel):
    id: str
    kind: Literal["fact", "preference", "tool_outcome", "scratchpad"]
    keywords: list[str]
    descriptor: str            # one short human-readable line
    value: dict                # structured payload
    artifact_id: str | None    # handle into the artifact store
    source: str
    run_id: str
    goal_id: str | None
    confidence: float
    created_at: datetime


class Artifact(BaseModel):
    id: str                    # "1", "2", ... incrementally
    content_type: str
    size_bytes: int
    source: str
    descriptor: str


class Goal(BaseModel):
    id: str
    text: str                  # short imperative description
    done: bool
    attach_artifact_id: str | None


class Observation(BaseModel):
    goals: list[Goal]

    @property
    def all_done(self) -> bool:
        return all(g.done for g in self.goals)

    def next_unfinished(self) -> Goal | None:
        for g in self.goals:
            if not g.done:
                return g
        return None


class ToolDef(BaseModel):
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    name: str
    arguments: dict


class DecisionOutput(BaseModel):
    answer: str | None         # exactly one of these two is populated
    tool_call: ToolCall | None

    @property
    def is_answer(self) -> bool:
        return self.answer is not None


# =====================================================================
# Client-Side Pydantic Tool Argument Validation Schemas
# =====================================================================


class WebSearchArgs(BaseModel):
    query: str
    max_results: int = 5


class FetchUrlArgs(BaseModel):
    url: str
    timeout: int = 20


class CreateCalendarReminderArgs(BaseModel):
    title: str
    date: str
    notes: str = ""


class GetTimeArgs(BaseModel):
    timezone: str = "UTC"


class CurrencyConvertArgs(BaseModel):
    amount: float
    from_currency: str
    to_currency: str


class ReadFileArgs(BaseModel):
    path: str


class ListDirArgs(BaseModel):
    path: str = "."


class CreateFileArgs(BaseModel):
    path: str
    content: str


class UpdateFileArgs(BaseModel):
    path: str
    content: str


class EditFileArgs(BaseModel):
    path: str
    find: str
    replace: str
    replace_all: bool = False


# Registry mapping tool names to their client-side Pydantic validation models
_ARG_SCHEMAS = {
    "web_search": WebSearchArgs,
    "fetch_url": FetchUrlArgs,
    "create_calendar_reminder": CreateCalendarReminderArgs,
    "get_time": GetTimeArgs,
    "currency_convert": CurrencyConvertArgs,
    "read_file": ReadFileArgs,
    "list_dir": ListDirArgs,
    "create_file": CreateFileArgs,
    "update_file": UpdateFileArgs,
    "edit_file": EditFileArgs,
}