"""Resumable interviews with scripted decisions and no live provider calls."""

import json

import pytest

from app import pipeline
from app.agent.clarify import InterviewExpired, Interviews
from app.llm import LLMError
from tests.test_agent import FakeLLM, Recorder
from tests.test_langchain import scripted_model
from tests.test_pipeline import DAY, _brief_reply


async def test_two_adaptive_questions_do_not_replay_model_calls():
    interviews = Interviews()
    sent = []
    llm = scripted_model(
        sent,
        {"content": '{"question":"Впервые?", "choices":["Да","Нет","Да"," "]}'},
        {"content": '{"question":"Что уже видели?", "choices":[]}'},
    )
    first = await interviews.start(1, llm, {"request": "Питер"})
    assert first["number"] == 1 and first["choices"] == ["Да", "Нет"]
    assert len(sent) == 1
    with pytest.raises(InterviewExpired):
        await interviews.answer(2, llm, first["handle"], "чужой ответ")
    second = await interviews.answer(1, llm, first["handle"], "Нет")
    assert second["number"] == 2 and second["handle"] != first["handle"]
    context = json.loads(sent[1]["messages"][1]["content"])
    assert context["answers"] == [{"question": "Впервые?", "answer": "Нет"}]
    with pytest.raises(InterviewExpired):
        await interviews.answer(1, llm, first["handle"], "повтор")
    result = await interviews.answer(1, llm, second["handle"], "Эрмитаж")
    assert first["trace_id"] == second["trace_id"] == result["trace_id"]
    assert result["clarifications"] == [
        *context["answers"],
        {"question": "Что уже видели?", "answer": "Эрмитаж"},
    ]
    assert not interviews.pending and len(sent) == 2


@pytest.mark.parametrize("reply", [{"question": None}, LLMError("unavailable"), TimeoutError()])
async def test_clear_or_unavailable_goes_straight_to_planning(reply):
    interviews = Interviews()
    result = await interviews.start(
        1, FakeLLM(structured=[reply]), {"request": "Хочу музеи в Туле"}
    )
    assert result["clarifications"] == [] and not interviews.pending


async def test_repeated_question_stops_and_keeps_answer():
    interviews = Interviews()
    llm = FakeLLM(structured=[{"question": "Что любите?"}, {"question": " что любите? "}])
    first = await interviews.start(1, llm, {"request": "Казань"})
    result = await interviews.answer(1, llm, first["handle"], "Историю")
    assert result["clarifications"] == [{"question": "Что любите?", "answer": "Историю"}]


async def test_expiry_erases_the_checkpoint():
    interviews = Interviews()
    llm = FakeLLM(structured=[{"question": "Что любите?"}])
    first = await interviews.start(1, llm, {"request": "Казань"})
    handle = first["handle"]
    _, thread, _ = interviews.pending[handle]
    config = {"configurable": {"thread_id": thread}}
    assert interviews.checkpoints.get(config)
    interviews._expire(handle)
    assert not interviews.checkpoints.get(config)
    with pytest.raises(InterviewExpired):
        await interviews.answer(1, llm, handle, "Историю")


async def test_brief_receives_the_answer_and_keeps_form_priority():
    req = pipeline.PlanRequest(
        request="Хочу погулять",
        city="Тула",
        clarifications=[{"question": "Что интересно?", "answer": "История тульского самовара"}],
    )
    llm = FakeLLM(structured=[_brief_reply()])
    brief = await pipeline._brief(req, llm, Recorder(), DAY, None)
    prompt = llm.seen[0][1]["content"]
    assert (
        "Хочу погулять" in prompt
        and "Что интересно?" in prompt
        and "История тульского самовара" in prompt
    )
    assert "История тульского самовара" not in llm.seen[0][0]["content"]
    assert brief.city == "Тула" and brief.interests[0].label == "история"
