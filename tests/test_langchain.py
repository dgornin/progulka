"""Cross the real LangChain graph, chat model and SDK boundary without a provider."""

import json
from dataclasses import replace
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

from app.agent.researcher import research
from app.agent.tools import tool_schemas
from app.config import settings
from app.llm import LLM, LLMError
from tests.test_agent import MUSEUM, Recorder, make_state


def scripted_model(sent: list[dict], *replies: dict[str, Any]) -> LLM:
    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        message = replies[len(sent) - 1]
        return httpx.Response(
            200,
            json={
                "id": "test",
                "model": "test",
                "object": "chat.completion",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
                        "message": {"role": "assistant", **message},
                    }
                ],
                "usage": {
                    "prompt_tokens": 15,
                    "completion_tokens": 5,
                    "total_tokens": 20,
                    "cost": 0.001,
                },
            },
        )

    client = AsyncOpenAI(
        base_url="https://llm.test/v1",
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    return LLM(client=client, model="test", reasoning="low")


async def test_mixed_tool_batch_preserves_raw_arguments_order_and_replay(tmp_path):
    sent = []
    calls = [
        {
            "id": str(i),
            "type": "function",
            "function": {"name": "get_place_details", "arguments": arguments},
        }
        for i, arguments in enumerate(['{"place_id":', '{"place_id":  "osm:node/1"}', "[1]"])
    ]
    base = scripted_model(sent, {"content": None, "tool_calls": calls}, {"content": "Готово."})
    base.cache_dir, base.replay = tmp_path, True
    first, replay = base.for_run(), base.for_run()
    traces = []
    for model in (first, replay):
        state = make_state()
        state.registry[MUSEUM.id] = MUSEUM
        events = Recorder()
        result = await research(model, state, events, max_steps=2, time_budget_s=10)
        assert (result.stop_reason, result.steps) == ("max_steps", 2)
        traces.append(events)

    assert traces[0] == traces[1]
    assert len(sent) == 2
    assert sent[0]["tools"] == tool_schemas()
    assert sent[0]["tool_choice"] == "auto" and sent[0]["max_tokens"] == 6000
    assert sent[0]["reasoning"] == {"effort": "low"}
    assistant, *answers = sent[1]["messages"][2:]
    assert assistant == {"role": "assistant", "content": "", "tool_calls": calls}
    assert [a["tool_call_id"] for a in answers] == ["0", "1", "2"]
    assert "invalid arguments" in answers[0]["content"]
    assert MUSEUM.name in answers[1]["content"]
    assert "invalid arguments" in answers[2]["content"]
    assert first.usage.as_dict() == {
        "llm_calls": 2,
        "cached_calls": 0,
        "prompt_tokens": 30,
        "completion_tokens": 10,
        "cost_usd": 0.002,
    }
    assert replay.usage.cached_calls == 2 and replay.usage.cost_usd == 0
    assert base.usage.calls == 0 and base.usage.cached_calls == 0


class City(BaseModel):
    city: str
    days: int = 1


async def test_chain_keeps_literal_text_and_corrects_json_without_silent_repairs():
    sent = []
    bad = '{"city":"Казань"'
    model = scripted_model(sent, {"content": bad}, {"content": '```json\n{"city":"Казань"}\n```'})
    request = [{"role": "user", "content": "Город {city}, время {time}"}]
    result = await model.structured(request, City, max_tokens=300)
    assert result == City(city="Казань", days=1)
    first, second = sent
    assert first["messages"][:1] == request and first["messages"][1]["role"] == "system"
    assert first["temperature"] == 0 and first["max_tokens"] == 300
    schema = first["response_format"]["json_schema"]
    assert schema["strict"] is False and schema["schema"]["required"] == ["city", "days"]
    assert second["messages"][:-2] == first["messages"]
    assert second["messages"][-2] == {"role": "assistant", "content": bad}
    assert "did not validate" in second["messages"][-1]["content"]
    assert model.usage.calls == 2


async def test_chain_limits_schema_corrections():
    sent = []
    model = scripted_model(sent, *[{"content": "{}"}] * 3)
    with pytest.raises(LLMError, match="valid City JSON"):
        await model.structured([{"role": "user", "content": "Город?"}], City)
    assert len(sent) == 3 and model.usage.calls == 3


@pytest.mark.parametrize(
    ("base_url", "extensions"),
    [("https://openrouter.ai/api/v1", True), ("https://platform.test/v1", False)],
)
async def test_provider_specific_fields_and_replay_directory(
    base_url, extensions, tmp_path, monkeypatch
):
    cfg = replace(
        settings,
        base_url=base_url,
        api_key="test-key",
        model_name="test-model",
        cache_dir=tmp_path,
        llm_replay=True,
        reasoning="off",
    )
    sent = []
    transport = scripted_model(sent, {"content": '{"city":"Казань"}'}, {"content": "OK"})

    def make_client(**options):
        assert options["base_url"] == base_url and options["api_key"] == "test-key"
        return transport.client

    monkeypatch.setattr("app.llm.AsyncOpenAI", make_client)
    llm = LLM.from_settings(cfg).for_run()
    assert (llm.cache_dir == tmp_path / "llm") == extensions
    result = await llm.structured([{"role": "user", "content": "Казань"}], City)
    await llm.ainvoke("Казань", tools=tool_schemas())
    assert result.city == "Казань"
    assert sent[0]["response_format"]["type"] == "json_schema"
    assert sent[1]["tools"] == tool_schemas()
    for request in sent:
        assert request["model"] == "test-model"
        assert ("usage" in request) == extensions
        assert ("reasoning" in request) == extensions
    await transport.client.close()


async def test_deepseek_json_validation_and_tools_use_the_native_wire_format():
    sent = []
    calls = [
        {"id": "p1", "type": "function", "function": {"name": "search_osm", "arguments": "{}"}}
    ]
    llm = scripted_model(
        sent,
        {"content": "{}"},
        {"content": '{"city":"Казань"}'},
        {"content": None, "tool_calls": calls},
    )
    llm.provider = "deepseek"
    llm.model = "deepseek-flash"
    request = [{"role": "user", "content": "Казань"}]
    result = await llm.structured(request, City)
    assert result.city == "Казань"
    assert len(sent) == 2  # malformed answer corrected using the same Pydantic schema
    assert sent[0]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in sent[0]["messages"][0]["content"]
    assert sent[0]["messages"][-1] == request[0]
    turn = await llm.ainvoke(request, tools=tool_schemas())
    assert turn.tool_calls[0]["id"] == "p1"
    assert sent[-1]["tools"] == tool_schemas()
    for payload in sent:
        assert payload["model"] == "deepseek-flash"
        assert payload["thinking"] == {"type": "disabled"}
        assert "reasoning" not in payload and "usage" not in payload
    await llm.client.close()


def test_deepseek_budget_uses_peak_prices_only_when_provider_omits_cost():
    llm = LLM(client=None, model="deepseek-flash", provider="deepseek")
    usage = {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 250, "completion_tokens": 100}
    llm._count({"usage": usage})
    assert llm.usage.cost_usd == pytest.approx((250 * 0.006 + 750 * 0.30 + 100 * 1.20) / 1e6)
    previous = llm.usage.cost_usd
    llm._count({"usage": {**usage, "cost": 0.0}})
    assert llm.usage.cost_usd == previous
