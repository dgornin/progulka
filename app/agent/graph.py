"""One LangGraph for both bounded ReAct agents.

Each invocation owns its conversation, counters and bound tools. The graph itself
is shared, even when several days run concurrently. Only domain state is persisted
by the pipeline: a later edit starts a new conversation with fresh budgets.
"""

import asyncio
import json
import operator
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command

from app.agent.tools import ToolOutcome, error_outcome, invoke_tool
from app.llm import ToolCall, ordered_calls
from app.models import AgentEvent, Emit, EventType

StopReason = Literal[
    "finished", "max_steps", "time_budget", "repeated_action", "no_tool_calls", "llm_error"
]
REPEAT_ERROR = "you already called this with these arguments; the results are above"


class Conversation(TypedDict, total=False):
    # Append, never merge by message id: two identical replies may be a repeated action.
    messages: Annotated[list[BaseMessage], operator.add]
    idle: bool
    calls: list[ToolCall]
    reason: StopReason


@dataclass
class AgentRun:
    model: Runnable[list[BaseMessage], AIMessage]
    tools: dict[str, StructuredTool]
    emit: Emit
    max_steps: int
    nudge: str
    warning: str
    # Checking a day after reassignment is progress. Researchers have no assignment.
    plan_key: Callable[[], str] | None = None
    # Count before awaiting so a timeout during a model call includes that step.
    steps: int = field(default=0, init=False)
    seen: Counter[tuple[str, str, str]] = field(default_factory=Counter, init=False)

    async def run(self, system: str, task: str, time_budget_s: float) -> StopReason:
        if self.max_steps <= 0:
            return "max_steps"
        try:
            async with asyncio.timeout(time_budget_s):
                result = await _GRAPH.ainvoke(
                    {"messages": [SystemMessage(content=system), HumanMessage(content=task)]},
                    context=self,
                    # Each model step visits at most one tool node.
                    config={"recursion_limit": 2 * self.max_steps + 2},
                )
                return result["reason"]
        except TimeoutError:
            return "time_budget"

    async def event(self, event_type: EventType, **data: Any) -> None:
        if self.plan_key is not None:
            data["agent"] = "planner"
        if event_type in {"tool_call", "tool_result"}:
            data["step"] = self.steps
        await self.emit(AgentEvent(type=event_type, data=data))

    def count(self, call: ToolCall, plan: str) -> int:
        # Finish attempts have their own guard, dependent on the current shortlist/checks.
        if call.name == ("finish_plan" if self.plan_key is not None else "finish_research"):
            return 1
        args = call.args
        key = (
            call.name,
            json.dumps(args, sort_keys=True) if isinstance(args, dict) else args.strip(),
            plan,
        )
        self.seen[key] += 1
        return self.seen[key]


async def _model(
    state: Conversation, runtime: Runtime[AgentRun]
) -> Command[Literal["tools", "model", "__end__"]]:
    run = runtime.context
    run.steps += 1
    reply = await run.model.ainvoke(state["messages"])
    if text := reply.text.strip():
        await run.event("thought", text=text)
    calls = ordered_calls(reply)
    if calls:
        return Command(update={"messages": [reply], "calls": calls, "idle": False}, goto="tools")
    if state.get("idle"):
        return Command(update={"reason": "no_tool_calls"}, goto=END)
    if run.steps >= run.max_steps:
        return Command(update={"reason": "max_steps"}, goto=END)
    return Command(
        update={"messages": [reply, HumanMessage(content=run.nudge)], "idle": True}, goto="model"
    )


async def _tools(
    state: Conversation, runtime: Runtime[AgentRun]
) -> Command[Literal["model", "__end__"]]:
    run = runtime.context
    calls = state["calls"]
    plan = run.plan_key() if run.plan_key is not None else ""
    counts = [run.count(call, plan) for call in calls]
    repeating = max(counts) >= 3
    # Even on the third check, let finish_plan judge the plan before falling back.
    if repeating and not (run.plan_key and any(c.name == "finish_plan" for c in calls)):
        return Command(update={"reason": "repeated_action"}, goto=END)

    for call in calls:
        await run.event("tool_call", id=call.id, name=call.name, args=call.args)

    async def invoke(i: int) -> ToolOutcome:
        if counts[i] >= 2:
            return error_outcome(REPEAT_ERROR)
        return await invoke_tool(run.tools, calls[i])

    indices = range(len(calls))
    if run.plan_key is None:
        outcomes = await asyncio.gather(*(invoke(i) for i in indices))
    else:
        # OSRM's timeout includes waiting for the host lock. Sequential checks also
        # see all prior assignments, and finish_plan must see all of this turn's checks.
        by_index = {}
        for i in sorted(indices, key=lambda i: calls[i].name == "finish_plan"):
            by_index[i] = await invoke(i)
        outcomes = [by_index[i] for i in indices]

    messages: list[BaseMessage] = []
    for call, outcome in zip(calls, outcomes, strict=True):
        await run.event(
            "tool_result",
            id=call.id,
            name=call.name,
            args=call.args,
            summary=outcome.summary,
            count=outcome.count,
            error=outcome.error,
        )
        if outcome.candidate_event:
            await run.event("candidate", **outcome.candidate_event)
        messages.append(ToolMessage(content=outcome.content, tool_call_id=call.id))
    if any(outcome.finished for outcome in outcomes):
        return Command(update={"reason": "finished"}, goto=END)
    if repeating:
        return Command(update={"reason": "repeated_action"}, goto=END)
    if run.steps >= run.max_steps:
        return Command(update={"reason": "max_steps"}, goto=END)
    if run.steps == run.max_steps - 2:
        messages.append(HumanMessage(content=run.warning))
    return Command(update={"messages": messages}, goto="model")


_GRAPH = (
    StateGraph(Conversation, context_schema=AgentRun)
    .add_node("model", _model)
    .add_node("tools", _tools)
    .add_edge(START, "model")
    .compile()
)
