"""A small, resumable interview before the expensive planning run.

The decision and interrupt are separate nodes: resuming an interrupt re-enters its
node, and must not repeat a paid decision. Only pending conversations occupy memory.
"""

import asyncio
import json
import secrets
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from app.agent.prompts import CLARIFY
from app.llm import LLM, LLMError
from app.models import MAX_QUESTIONS
from app.profile import INTERESTS


class Question(BaseModel):
    question: str | None = Field(None, max_length=220)
    choices: list[str] = Field(default_factory=list, max_length=4)


class Interview(TypedDict, total=False):
    context: dict[str, Any]
    answers: list[dict[str, str]]
    question: dict[str, Any]


async def _decide(state: Interview, runtime: Runtime[LLM]) -> Command[Literal["ask", "__end__"]]:
    answers = state["answers"]
    if len(answers) >= MAX_QUESTIONS:
        return Command(goto=END)
    data = state["context"]
    if not data["request"]:
        # When only fields are present, missing information is known without an LLM.
        needs_city = not (data.get("city") or data["profile"].get("home_city"))
        preferences, profile = data["preferences"], data["profile"]
        excluded = set(preferences["less"]) | set(profile["avoid"])
        if needs_city and not answers:
            question = Question(question="В каком городе будем гулять?")
        elif (
            (answers and not needs_city)
            or preferences["more"]
            or set(profile["interests"]) - excluded
        ):
            return Command(goto=END)
        else:
            topics = ("history", "nature", "architecture", "food", "coffee", "views")
            question = Question(
                question="Что хочется увидеть в первую очередь?",
                choices=[INTERESTS[key].label for key in topics if key not in excluded][:4],
            )
    else:
        messages = [
            {"role": "system", "content": CLARIFY},
            {
                "role": "user",
                "content": json.dumps({**data, "answers": answers}, ensure_ascii=False),
            },
        ]
        try:
            async with asyncio.timeout(15):
                question = await runtime.context.structured(
                    messages, Question, max_retries=0, max_tokens=300, timeout=12
                )
        except (LLMError, TimeoutError):
            return Command(goto=END)
    text = (question.question or "").strip()
    if not text or any(a["question"].casefold() == text.casefold() for a in answers):
        return Command(goto=END)
    choices = list(dict.fromkeys(c.strip() for c in question.choices if 0 < len(c.strip()) <= 100))
    return Command(
        update={"question": {"question": text, "choices": choices, "number": len(answers) + 1}},
        goto="ask",
    )


def _ask(state: Interview) -> Command[Literal["decide", "__end__"]]:
    answer = interrupt(state["question"])
    if not answer:
        return Command(goto=END)
    pair = {"question": state["question"]["question"], "answer": answer}
    return Command(update={"answers": [*state["answers"], pair]}, goto="decide")


class InterviewExpired(LookupError):
    """An expired, already used or foreign handle must look the same."""


class Interviews:
    """One-use handles are scoped to a traveller and expire after 15 minutes."""

    def __init__(self):
        self.checkpoints = InMemorySaver()
        self.graph = (
            StateGraph(Interview, context_schema=LLM)
            .add_node("decide", _decide)
            .add_node("ask", _ask)
            .add_edge(START, "decide")
            .compile(checkpointer=self.checkpoints)
        )
        self.pending: dict[str, tuple[int, str, asyncio.TimerHandle]] = {}

    def _expire(self, handle: str) -> None:
        if item := self.pending.pop(handle, None):
            item[2].cancel()
            self.checkpoints.delete_thread(item[1])

    async def start(self, uid: int, llm: LLM, data: dict) -> dict:
        return await self._advance(
            uid, llm, secrets.token_hex(16), {"context": data, "answers": []}
        )

    async def answer(self, uid: int, llm: LLM, handle: str, answer: str) -> dict:
        item = self.pending.get(handle)
        if not item or item[0] != uid:
            raise InterviewExpired("Уточнение устарело. Запустите планирование заново.")
        del self.pending[handle]
        item[2].cancel()
        return await self._advance(uid, llm, item[1], Command(resume=answer.strip()))

    async def _advance(self, uid: int, llm: LLM, thread: str, update: dict | Command) -> dict:
        paused = False
        try:
            result = await self.graph.ainvoke(
                update, {"configurable": {"thread_id": thread}}, context=llm
            )
            if pauses := result.get("__interrupt__"):
                if len(self.pending) >= 256:
                    self._expire(next(iter(self.pending)))
                handle = secrets.token_urlsafe(24)
                timer = asyncio.get_running_loop().call_later(900, self._expire, handle)
                self.pending[handle] = (uid, thread, timer)
                paused = True
                return {"trace_id": thread, "handle": handle, **pauses[0].value}
            return {"trace_id": thread, "clarifications": result["answers"]}
        finally:
            if not paused:
                self.checkpoints.delete_thread(thread)
