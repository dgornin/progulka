"""Async LangChain chat model for OpenAI-compatible endpoints.

Keep the provider transport here: the demo replays exact requests and raw responses,
including tool argument strings. OpenRouter reports the price in usage.cost and may
send errors under HTTP 200. Only this layer retries provider failures. A recording
never goes to disk, even in replay mode.
"""

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

from langchain.chat_models import BaseChatModel
from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages import BaseMessage, convert_to_openai_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

from app.config import DEEPSEEK_MODEL, Settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

REQUEST_TIMEOUT_S = 60
# Per attempt, for the small structured answers (brief, outline, feedback) whose whole
# step the pipeline cuts at 60 s: a stalled first attempt still leaves room for a second.
SHORT_REQUEST_TIMEOUT_S = 25
RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 4


class LLMError(RuntimeError):
    """A provider failure that survived retries. Carries only the provider's message."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string as the model produced it; parsing is the caller's job

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }

    @cached_property
    def args(self) -> dict[str, Any] | str:
        # Keep malformed calls in the batch so the model can correct them next turn.
        try:
            value = json.loads(self.arguments)
        except json.JSONDecodeError:
            return self.arguments
        return value if isinstance(value, dict) else self.arguments


def assistant_message(content: str | None, calls: list[ToolCall]) -> AIMessage:
    valid, invalid = [], []
    for call in calls:
        args = call.args
        target = valid if isinstance(args, dict) else invalid
        target.append({"id": call.id, "name": call.name, "args": args})
    # LangChain splits invalid calls out. Preserve the original order and whitespace
    # for the planner, tool replies and previously recorded replay keys.
    return AIMessage(
        content=content or "",
        tool_calls=valid,
        invalid_tool_calls=invalid,
        additional_kwargs={"tool_calls": [c.as_dict() for c in calls]} if calls else {},
    )


def wire_messages(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    result = convert_to_openai_messages(messages)
    for message, item in zip(messages, result, strict=True):
        if isinstance(message, AIMessage) and (raw := message.additional_kwargs.get("tool_calls")):
            item["tool_calls"] = raw
    return result


def ordered_calls(message: AIMessage) -> list[ToolCall]:
    if "tool_calls" in message.additional_kwargs:
        return _parse_calls(message.additional_kwargs)
    # Native LangChain replies may carry parsed calls only.
    return [
        ToolCall(call["id"], call["name"], json.dumps(call["args"])) for call in message.tool_calls
    ]


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cached_calls: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": self.calls,
            "cached_calls": self.cached_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": round(self.cost_usd, 5),
        }


# Parallel day agents share the request counter. Each task and its children
# inherit a separate stage counter, so concurrent calls cannot bleed across days.
stage_usage: ContextVar[tuple[Usage, Usage] | None] = ContextVar("stage_usage", default=None)


class LLM(BaseChatModel):
    # Exclude the SDK client from graph serialization and traces.
    client: AsyncOpenAI | None = Field(exclude=True, repr=False)
    model: str
    temperature: float = 0.2
    reasoning: str = "off"
    provider: Literal["openrouter", "deepseek", "compatible"] = "openrouter"
    cache_dir: Path | None = None
    replay: bool = False
    usage: Usage = Field(default_factory=Usage)
    cache: bool = False  # only the explicit, per-request replay policy may cache responses

    @property
    def _llm_type(self) -> str:
        return f"progulka-{self.provider}"

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("Use ainvoke with the asynchronous chat client")

    def bind_tools(
        self, tools: Sequence[Any], *, tool_choice: str | None = "auto", **kwargs: Any
    ) -> Runnable:
        return self.bind(
            tools=[convert_to_openai_tool(tool) for tool in tools],
            tool_choice=tool_choice,
            **kwargs,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "LLM":
        if not settings.api_key or not settings.model_name:
            raise RuntimeError("Set DEEPSEEK_API_KEY or API_KEY and MODEL_NAME (see .env.example)")
        # Do not let a recording for the same model id on a different provider
        # mask an incompatible endpoint. Preserve existing OpenRouter demo paths.
        host = urlsplit(settings.base_url).hostname
        provider = {"openrouter.ai": "openrouter", "api.deepseek.com": "deepseek"}.get(
            host, "compatible"
        )
        cache_dir = settings.cache_dir / "llm"
        if provider != "openrouter":
            cache_dir /= hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest()
        client = AsyncOpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=REQUEST_TIMEOUT_S,
            max_retries=0,  # _call_with_retries is the only retry layer
        )
        return cls(
            client=client,
            model=settings.model_name,
            temperature=settings.temperature,
            reasoning=settings.reasoning,
            provider=provider,
            cache_dir=cache_dir,
            replay=settings.llm_replay,
        )

    def for_run(self) -> "LLM":
        """Same client and settings, fresh usage counters: one per user request."""
        return self.model_copy(update={"usage": Usage()})

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 2500,
        response_format: dict[str, Any] | None = None,
        model: str | None = None,
        replay_allowed: bool = True,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        request: dict[str, Any] = {
            "model": model or self.model,
            "messages": wire_messages(messages),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            request["tools"] = tools
            request["tool_choice"] = tool_choice or "auto"
        if stop:
            request["stop"] = stop
        if response_format:
            request["response_format"] = response_format
        # Other Chat Completions endpoints can reject these OpenRouter extensions.
        extra_body = {}
        if self.provider == "deepseek":
            # Flash thinks by default. Keep the existing short step budgets and
            # tool history contract by explicitly choosing non-thinking mode.
            extra_body = {"thinking": {"type": "disabled"}}
        elif self.provider == "openrouter":
            effort = {"enabled": False} if self.reasoning == "off" else {"effort": self.reasoning}
            extra_body = {"reasoning": effort, "usage": {"include": True}}

        replay = self.replay and replay_allowed
        raw = self._cache_get(request) if replay else None
        if raw is not None:
            for counter in self._counters():
                counter.cached_calls += 1
        else:
            if replay:
                # A rehearsed run that misses here differs from the rehearsal (another
                # date, prompt or source answer) and from now on goes to the provider.
                log.warning("LLM replay miss: calling the provider")
            raw = await self._call_with_retries(request, extra_body, timeout)
            if replay:
                self._cache_put(request, raw)
            self._count(raw)
        msg = raw["choices"][0].get("message") or {}
        answer = assistant_message(msg.get("content"), _parse_calls(msg))
        return ChatResult(generations=[ChatGeneration(message=answer)])

    async def structured(
        self,
        messages: list[dict[str, Any]],
        schema: type[T],
        max_retries: int = 2,
        max_tokens: int = 2500,
        timeout: float | None = None,
    ) -> T:
        """Return a validated `schema` instance; feed validation errors back on failure."""
        json_schema = _require_all(schema.model_json_schema())
        # Pass user/source text and the schema as literal messages: JSON braces
        # and template-like names in a place description must never be expanded.
        instruction = SystemMessage(
            content="Reply with a single JSON object that matches this JSON Schema. "
            "No prose, no markdown fences.\n" + json.dumps(json_schema, ensure_ascii=False)
        )
        request = MessagesPlaceholder("request")
        if self.provider == "deepseek":
            # DeepSeek JSON mode accepts json_object, not a response schema.
            # Keep the schema in the system prompt and validate every reply below.
            parts = [instruction, request]
            response_format = {"type": "json_object"}
        else:
            parts = [request, instruction]
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": json_schema, "strict": False},
            }
        prompt = ChatPromptTemplate.from_messages([*parts, MessagesPlaceholder("corrections")])
        chain = (
            prompt
            | self.bind(
                temperature=0,
                max_tokens=max_tokens,
                response_format=response_format,
                timeout=timeout,
            )
            | StrOutputParser()
        )
        corrections: list[BaseMessage] = []
        last_error = ""
        for _ in range(max_retries + 1):
            text = await chain.ainvoke({"request": messages, "corrections": corrections})
            # Strict JSON decoding is intentional: a partial object can otherwise be
            # repaired silently and Pydantic defaults would mask missing fields.
            try:
                return schema.model_validate(json.loads(_extract_json(text)))
            except (json.JSONDecodeError, ValidationError) as e:
                last_error = str(e)[:1500]
                corrections.extend(
                    [
                        AIMessage(content=text),
                        HumanMessage(
                            content="That JSON did not validate against the schema:\n"
                            f"{last_error}\nReturn the corrected JSON object only."
                        ),
                    ]
                )
        raise LLMError(f"model did not return valid {schema.__name__} JSON: {last_error}")

    async def _call_with_retries(
        self, request: dict[str, Any], extra_body: dict[str, Any], timeout: float | None
    ) -> dict[str, Any]:
        options = {"timeout": timeout} if timeout else {}
        delay = 2.0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                resp = await self.client.chat.completions.create(
                    **request, extra_body=extra_body, **options
                )
                raw = resp.model_dump()
                # OpenRouter may answer 200 with {"error": {...}} and no choices when the
                # upstream provider is busy; treat it like a 502 and retry.
                if not raw.get("choices"):
                    err = (raw.get("error") or {}) if isinstance(raw.get("error"), dict) else {}
                    raise LLMError(err.get("message") or "provider returned no choices", 502)
                return raw
            except APIStatusError as e:
                status = e.status_code
                # The SDK has already unwrapped {"error": {...}} into e.body. e.message holds
                # the raw response, which carries the account id: never pass it on.
                body = e.body if isinstance(e.body, dict) else {}
                message = body.get("message") or f"HTTP {status}"
                if status not in RETRY_STATUSES or attempt == MAX_ATTEMPTS:
                    raise LLMError(message, status) from e
            except (APIConnectionError, APITimeoutError) as e:
                if attempt == MAX_ATTEMPTS:
                    raise LLMError(f"connection to the LLM provider failed: {e}", 504) from e
            except LLMError:
                if attempt == MAX_ATTEMPTS:
                    raise
            await asyncio.sleep(delay)
            delay *= 2
        raise LLMError("unreachable")

    def _counters(self) -> Iterator[Usage]:
        yield self.usage
        active = stage_usage.get()
        if active and active[0] is self.usage:
            yield active[1]

    def _count(self, raw: dict[str, Any]) -> None:
        usage = raw.get("usage") or {}
        prompt = usage.get("prompt_tokens") or 0
        output = usage.get("completion_tokens") or 0
        cost = usage.get("cost")
        if cost is None and self.provider == "deepseek" and self.model == DEEPSEEK_MODEL:
            # DeepSeek reports tokens, not dollars. Budget at peak rates even on
            # holidays and off-peak hours so the daily guard stays conservative.
            # https://api-docs.deepseek.com/quick_start/pricing/
            cached = min(usage.get("prompt_cache_hit_tokens") or 0, prompt)
            cost = (0.006 * cached + 0.30 * (prompt - cached) + 1.20 * output) / 1_000_000
        for counter in self._counters():
            counter.calls += 1
            counter.prompt_tokens += prompt
            counter.completion_tokens += output
            counter.cost_usd += float(cost or 0.0)

    def _cache_key(self, request: dict[str, Any]) -> str:
        blob = json.dumps(request, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _cache_get(self, request: dict[str, Any]) -> dict[str, Any] | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{self._cache_key(request)}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def _cache_put(self, request: dict[str, Any], raw: dict[str, Any]) -> None:
        if not self.cache_dir:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{self._cache_key(request)}.json"
        path.write_text(json.dumps(raw, ensure_ascii=False))


def _parse_calls(msg: dict[str, Any]) -> list[ToolCall]:
    return [
        ToolCall(
            id=tc["id"],
            name=tc["function"]["name"],
            arguments=tc["function"].get("arguments") or "{}",
        )
        for tc in (msg.get("tool_calls") or [])
    ]


def _require_all(json_schema: dict[str, Any]) -> dict[str, Any]:
    """List every property as required; nullable ones may still be null.

    Providers compile the schema into a grammar, and optional properties make that
    expensive: a 15-field all-optional schema stalled for minutes on Claude via
    OpenRouter, while the same schema with every field required answered in seconds.
    Validation is unchanged: the pydantic model keeps its defaults.
    """
    for node in [json_schema, *json_schema.get("$defs", {}).values()]:
        if "properties" in node:
            node["required"] = list(node["properties"])
    return json_schema


def _extract_json(text: str) -> str:
    """Models sometimes wrap JSON in ``` fences or add a sentence; take the object."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        return fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text
