"""Cross the DeepSeek JSON adapter with scripted HTTP replies only."""

import json
from dataclasses import replace

import pytest

from app.config import DEEPSEEK_MODEL, DEEPSEEK_URL
from app.llm import LLM
from eval import judge
from tests.test_langchain import scripted_model


def sample():
    return next(
        r
        for r in judge.cases(judge.DEFAULT)
        if r["query"] == "spb-constructivism" and r["system"] == "agent"
    )


def reply():
    return {
        "verdicts": [
            {
                "criterion": i,
                "presence": v,
                "evidence": [1] if v == "yes" else [],
                "reason": "Тестовое пояснение",
            }
            for i, v in enumerate(["yes", "no", "unsure", "yes"], 1)
        ]
    }


def test_blind_annotation_and_stable_route_ids(tmp_path):
    routes = judge.cases(judge.DEFAULT)
    assert len(routes) == len({r["id"] for r in routes}) == 16
    assert len({r["query"] for r in routes}) == 8
    html = judge.annotation_form(routes)
    assert "anthropic/" not in html and "baseline_stops" not in html
    assert "__ROUTES__" not in html
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            [
                {
                    "id": "spb-constructivism",
                    "model": "test",
                    "agent_stops": [["</script><img>"], ["парк"]],
                }
            ]
        )
    )
    [case] = judge.cases(source)
    assert len(case["data"]["stops"]) == 2
    assert "</script><img>" not in judge.annotation_form([case])
    source.write_text(source.read_text().replace("<img>", "changed"))
    assert case["id"] != judge.cases(source)[0]["id"]


async def test_deepseek_reviews_and_agreement(tmp_path, monkeypatch):
    sent = []
    base = scripted_model(sent, {"content": json.dumps(reply())})
    base.provider, base.model = "deepseek", DEEPSEEK_MODEL
    monkeypatch.setattr(
        judge,
        "settings",
        replace(judge.settings, base_url=DEEPSEEK_URL, model_name=DEEPSEEK_MODEL, api_key="test"),
    )
    monkeypatch.setattr(LLM, "from_settings", lambda settings: base)
    case = sample()
    path = tmp_path / "reviews.json"
    doc = await judge.run([case], path)
    assert doc == json.loads(path.read_text())
    [request] = sent
    assert request["model"] == DEEPSEEK_MODEL and request["temperature"] == 0
    assert request["response_format"]["type"] == "json_object"
    assert json.loads(request["messages"][-1]["content"]) == case["data"]
    assert case["model"] not in json.dumps(request)
    text = judge.report(doc)
    assert "1/2 (50.0%)" in text and "1/1 (100.0%)" in text and "$0.00100" in text
    assert "не измерено" in text
    compared = judge.report(doc, {case["id"]: ["yes", "no", "no", "no"]})
    assert "2/3 (66.7%)" in compared and "0/1 (0.0%)" in compared
    assert "музеи · no / yes" in compared
    for invalid in [{"wrong": ["yes"]}, {case["id"]: ["yes"]}, {case["id"]: ["wrong"] * 4}, {}]:
        with pytest.raises(ValueError):
            judge.report(doc, invalid)


@pytest.mark.parametrize("change", [{"criterion": 2}, {"evidence": []}, {"evidence": [999]}])
async def test_bad_evidence_does_not_count_as_a_miss(change):
    payload = reply()
    payload["verdicts"][0].update(change)
    llm = scripted_model([], {"content": json.dumps(payload)})
    item = await judge.evaluate(llm, sample())
    assert item["error"] == "ValueError" and "verdicts" not in item
    assert "0 из 1" in judge.report({"judge": "mock", "routes": [item]})


async def test_wrong_provider_fails_before_network(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "settings", replace(judge.settings, base_url="https://unused.test"))
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        await judge.run([sample()], tmp_path / "unused.json")


def test_codex_labels_cover_the_reference_set_without_claiming_human_review():
    routes = judge.cases(judge.DEFAULT)
    labels = json.loads((judge.HERE / "labels/codex.json").read_text())
    assert labels.keys() == {r["id"] for r in routes}
    for route in routes:
        values = labels[route["id"]]
        assert len(values) == len(route["data"]["criteria"])
        assert set(values) <= set(judge.ANSWERS)

    case = sample()
    row = {**case, **reply(), "usage": {"cost_usd": 0, "llm_calls": 1}}
    text = judge.report({"judge": "mock", "routes": [row]}, {row["id"]: labels[row["id"]]})
    assert "Сверено с разметкой 1 из 1" in text
    assert "человек" not in text
