"""One compact timeline per request. Never serialize an AgentEvent wholesale:
even a stage label can contain a user's feedback or a model response.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import get_args

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.graph import StopReason
from app.agent.planner import planner_tool_schemas
from app.agent.tools import tool_schemas
from app.db import AgentTrace, User, utcnow
from app.llm import LLM
from app.models import AgentEvent

log = logging.getLogger(__name__)
TOOLS = {t["function"]["name"] for t in tool_schemas() + planner_tool_schemas()}
STAGES = {
    "brief",
    "weather",
    "outline",
    "research",
    "synthesize",
    "optimize",
    "route",
    "validate",
    "repair",
    "write",
    "feedback",
    "memory",
}
MAX_EVENTS = 2000
PAGE_SIZE = 25


@dataclass
class Trace:
    user_id: int
    kind: str
    llm: LLM
    journey_id: str | None = None
    model: str | None = None  # speech may override the base chat model
    accounted: bool = False
    status: str = "cancelled"
    started_at: float = field(default_factory=time.monotonic)
    events: list[dict] = field(default_factory=list)
    omitted: int = 0

    def record(self, event: AgentEvent) -> None:
        data = event.data
        item = {"type": event.type, "ms": round((time.monotonic() - self.started_at) * 1000)}
        name = data.get("name")
        if event.type == "stage" and isinstance(name, str) and name in STAGES:
            item["name"] = name
            item["status"] = "start" if data.get("status") == "start" else "done"
            detail = data.get("detail")
            if isinstance(detail, dict) and name in {"research", "synthesize", "repair"}:
                if detail.get("stop_reason") in (*get_args(StopReason), "error"):
                    item["reason"] = detail["stop_reason"]
                if type(detail.get("steps")) is int:
                    item["steps"] = detail["steps"]
                if name == "synthesize":
                    item["fallback"] = "places" not in detail
        elif event.type in {"tool_call", "tool_result"}:
            item["name"] = name if isinstance(name, str) and name in TOOLS else "unknown"
            if type(data.get("step")) is int:
                item["step"] = data["step"]
            if event.type == "tool_result":
                item["error"] = bool(data.get("error"))
                if type(data.get("count")) is int:
                    item["count"] = data["count"]
        elif event.type != "warning":
            return
        if type(data.get("day")) is int:
            item["day"] = data["day"]
        if data.get("agent") == "planner":
            item["planner"] = True
        # Always retain stage endings, including the stop reason after a tool storm.
        if len(self.events) >= MAX_EVENTS and event.type != "stage":
            self.omitted += 1
        else:
            self.events.append(item)


class TraceStore:
    def __init__(self, db: async_sessionmaker[AsyncSession]):
        self.db = db

    async def save(self, trace: Trace) -> None:
        """A telemetry outage must not turn a saved journey into a failed request."""
        try:
            llm = trace.llm
            row = AgentTrace(
                user_id=trace.user_id,
                kind=trace.kind,
                journey_id=trace.journey_id,
                accounted=trace.accounted,
                status=trace.status,
                finished_at=utcnow(),
                elapsed_ms=round((time.monotonic() - trace.started_at) * 1000),
                model=trace.model or llm.model,
                cost_usd=llm.usage.cost_usd,
                usage=llm.usage.as_dict(),
                events=trace.events,
                omitted=trace.omitted,
            )
            async with self.db.begin() as s:
                s.add(row)
        except Exception as exc:
            log.warning("Failed to save agent trace (%s)", type(exc).__name__)

    async def page(self, user_id: int | None, before: int | None) -> dict:
        # Keep the JSON timelines off the list query.
        t = AgentTrace
        query = select(
            t.id,
            t.user_id,
            User.email,
            t.kind,
            t.journey_id,
            t.status,
            t.model,
            t.elapsed_ms,
            t.finished_at,
            t.cost_usd,
            t.usage,
            t.omitted,
        ).join(User)
        if user_id is not None:
            query = query.where(t.user_id == user_id)
        if before is not None:
            query = query.where(t.id < before)
        async with self.db() as s:
            rows = (await s.execute(query.order_by(t.id.desc()).limit(PAGE_SIZE + 1))).mappings()
            items = [dict(row) for row in rows]
        return {
            "items": items[:PAGE_SIZE],
            "before": items[PAGE_SIZE - 1]["id"] if len(items) > PAGE_SIZE else None,
        }

    async def events(self, trace_id: int) -> list[dict] | None:
        async with self.db() as s:
            return await s.scalar(select(AgentTrace.events).where(AgentTrace.id == trace_id))
