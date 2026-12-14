"""Regression tests for per-day accounting and upgrading pre-grouping databases."""

import asyncio

import pytest

from app.db import connect, create_schema
from app.models import AgentEvent
from app.store import Store
from app.traces import Trace
from tests.test_langchain import scripted_model


async def test_parallel_stage_usage_is_isolated_across_days():
    llm = scripted_model([], *[{"content": "OK"}] * 3)
    trace = Trace(1, "plan", llm)
    barrier = asyncio.Barrier(2)

    async def research(day):
        def stage(status):
            data = {"day": day, "name": "research", "status": status}
            trace.record(AgentEvent(type="stage", data=data))

        stage("start")
        await barrier.wait()
        for _ in range(day + 1):
            await asyncio.create_task(llm.ainvoke("test"))
        stage("done")

    await asyncio.gather(research(0), research(1))
    results = {e["day"]: e for e in trace.events if e["status"] == "done"}
    for day in (0, 1):
        assert results[day]["elapsed_ms"] >= 0
        assert results[day]["usage"]["llm_calls"] == day + 1
        assert results[day]["cost_usd"] == pytest.approx(0.001 * (day + 1))
    assert llm.usage.cost_usd == pytest.approx(0.003)


async def test_upgrade_preserves_independent_legacy_requests(tmp_path):
    engine = connect(f"sqlite+aiosqlite:///{tmp_path / 'old.db'}")
    try:
        await create_schema(engine)
        store = Store(engine)
        user = await store.create_user("test@example.com", "hash", "Анна")
        for kind in ("clarify", "plan"):
            trace = Trace(user.id, kind, scripted_model([]), status="finished")
            trace.record(AgentEvent(type="warning", data={}))
            await store.traces.save(trace)
        async with engine.begin() as conn:
            await conn.exec_driver_sql("DROP INDEX ix_agent_traces_trace_id")
            await conn.exec_driver_sql("ALTER TABLE agent_traces DROP COLUMN trace_id")
        await create_schema(engine)
        await create_schema(engine)
        page = await store.traces.page(user.id, None)
        assert [row["trace_id"] for row in page["items"]] == ["legacy-2", "legacy-1"]
        assert (await store.traces.events(2))[0]["type"] == "warning"
    finally:
        await engine.dispose()


def test_nested_stage_restores_parent_counter():
    llm = scripted_model([])
    trace = Trace(1, "plan", llm)

    def stage(name, status):
        trace.record(AgentEvent(type="stage", data={"name": name, "status": status, "day": 0}))

    stage("repair", "start")
    llm._count({"usage": {"cost": 0.001}})
    stage("validate", "start")
    stage("validate", "done")
    llm._count({"usage": {"cost": 0.002}})
    stage("repair", "done")
    assert trace.events[2]["cost_usd"] == 0
    assert trace.events[3]["cost_usd"] == pytest.approx(0.003)
