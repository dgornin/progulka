"""Group request timelines by planning interaction. Never serialize an AgentEvent wholesale:
even a stage label can contain a user's feedback or a model response.
"""

import logging
import secrets
import time
from dataclasses import dataclass, field
from typing import get_args

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.graph import StopReason
from app.agent.planner import planner_tool_schemas
from app.agent.tools import tool_schemas
from app.db import AgentTrace, User, utcnow
from app.llm import LLM, Usage, stage_usage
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
    trace_id: str = field(default_factory=lambda: secrets.token_hex(16))
    interview_id: str | None = None
    accounted: bool = False
    status: str = "cancelled"
    started_at: float = field(default_factory=time.monotonic)
    events: list[dict] = field(default_factory=list)
    omitted: int = 0
    active: dict[tuple[int | None, str], tuple[int, Usage]] = field(default_factory=dict)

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
        if event.type == "stage":
            key = (item.get("day"), name)
            if item["status"] == "start":
                counter = Usage()
                self.active[key] = (item["ms"], counter)
                stage_usage.set((self.llm.usage, counter))
            elif opened := self.active.pop(key, None):
                start, counter = opened
                item["elapsed_ms"] = item["ms"] - start
                item["cost_usd"] = counter.cost_usd
                item["usage"] = counter.as_dict()
                # Repair can nest routing and validation. Resume the enclosing
                # counter only within the same day, never a parallel worker's.
                parent = next(
                    (self.active[k][1] for k in reversed(self.active) if k[0] == key[0]), None
                )
                stage_usage.set((self.llm.usage, parent) if parent else None)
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
                trace_id=trace.trace_id,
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
                if trace.interview_id and trace.kind in {"plan", "group_plan"}:
                    # Take SQLite's writer lock first. Concurrent submissions of the
                    # same form must not merge two plans, even if both finish together.
                    await s.flush()
                    last = await s.scalar(
                        select(AgentTrace)
                        .where(
                            AgentTrace.user_id == trace.user_id,
                            AgentTrace.trace_id == trace.interview_id,
                        )
                        .order_by(AgentTrace.id.desc())
                        .limit(1)
                    )
                    if last and last.kind == "clarify" and last.status == "finished":
                        row.trace_id = last.trace_id
        except Exception as exc:
            log.warning("Failed to save agent trace (%s)", type(exc).__name__)

    async def page(self, user_id: int | None, before: int | None) -> dict:
        # Page groups before fetching metadata. A page boundary must never
        # put the final plan on one page and its clarifications on another.
        t = AgentTrace
        last = func.max(t.id)
        groups = select(t.user_id, t.trace_id, last.label("latest")).group_by(t.user_id, t.trace_id)
        if user_id is not None:
            groups = groups.where(t.user_id == user_id)
        if before is not None:
            groups = groups.having(last < before)
        page = groups.order_by(last.desc()).limit(PAGE_SIZE + 1).subquery()
        query = (
            select(
                t.id,
                t.user_id,
                User.email,
                t.trace_id,
                t.kind,
                t.journey_id,
                t.status,
                t.model,
                t.elapsed_ms,
                t.finished_at,
                t.cost_usd,
                t.usage,
                t.omitted,
            )
            .select_from(t)
            .join(page, (t.user_id == page.c.user_id) & (t.trace_id == page.c.trace_id))
            .join(User, User.id == t.user_id)
            .order_by(page.c.latest.desc(), t.id)
        )
        grouped = {}
        async with self.db() as s:
            for row in (await s.execute(query)).mappings():
                grouped.setdefault((row.user_id, row.trace_id), []).append(dict(row))
        items = [_summary(spans) for spans in grouped.values()]
        return {
            "items": items[:PAGE_SIZE],
            "before": items[PAGE_SIZE - 1]["id"] if len(items) > PAGE_SIZE else None,
        }

    async def events(self, span_id: int) -> list[dict] | None:
        async with self.db() as s:
            return await s.scalar(select(AgentTrace.events).where(AgentTrace.id == span_id))


def _summary(spans: list[dict]) -> dict:
    """The last operation determines the outcome. Sum active time, not human wait."""
    cost = sum(s["cost_usd"] for s in spans)
    usage = {
        key: sum(s["usage"].get(key, 0) for s in spans)
        for key in ("llm_calls", "cached_calls", "prompt_tokens", "completion_tokens")
    }
    return {
        **spans[-1],
        "elapsed_ms": sum(s["elapsed_ms"] for s in spans),
        "cost_usd": cost,
        "usage": {**usage, "cost_usd": round(cost, 5)},
        "omitted": sum(s["omitted"] for s in spans),
        "spans": [
            {
                key: s[key]
                for key in ("id", "kind", "status", "model", "elapsed_ms", "cost_usd", "usage")
            }
            for s in spans
        ],
    }
