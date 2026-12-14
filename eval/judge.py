"""Blind route evaluation. Only the explicit 'run' subcommand can call DeepSeek."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, StrictInt

from app.agent.prompts import ROUTE_JUDGE
from app.config import DEEPSEEK_MODEL, DEEPSEEK_URL, settings
from app.llm import LLM, LLMError

HERE = Path(__file__).parent
DEFAULT = HERE / "results/anthropic__claude-haiku-5.5.json"
ANSWERS = ("yes", "no", "unsure")


class Verdict(BaseModel, extra="forbid"):
    criterion: StrictInt
    presence: Literal["yes", "no", "unsure"]
    evidence: list[StrictInt]
    reason: str = Field(min_length=1, max_length=300)


class Review(BaseModel, extra="forbid"):
    verdicts: list[Verdict]


def digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def cases(path: Path) -> list[dict]:
    queries = {q["id"]: q for q in json.loads((HERE / "queries.json").read_text())}
    result = {}
    for row in json.loads(path.read_text()):
        query = queries[row["id"]]
        criteria = [
            {"number": i, "kind": kind, "topic": topic}
            for i, (kind, topic) in enumerate(
                [("interest", t) for t in query["interests"]]
                + [("avoid", t) for t in query.get("judge_avoid", query["avoid"])],
                1,
            )
        ]
        for system in ("agent", "baseline"):
            stops = row.get(system + "_stops")
            if not stops:
                continue
            if isinstance(stops[0], list):
                stops = [stop for day in stops for stop in day]
            if not stops or not all(isinstance(s, str) and s.strip() for s in stops):
                raise ValueError(f"Invalid stops for {row['id']}")
            data = {
                "request": query["request"],
                "criteria": criteria,
                "stops": [{"number": i, "name": name} for i, name in enumerate(stops, 1)],
            }
            # A changed route or rubric invalidates its labels. Neither reviewer
            # sees the generating model, system, metrics or the other review.
            key = digest({"data": data, "system": system, "model": row["model"]})
            if key in result:
                raise ValueError("Duplicate route")
            result[key] = dict(
                id=key, query=row["id"], model=row["model"], system=system, data=data
            )
    if not result:
        raise ValueError("No agent or baseline routes to judge")
    return [result[key] for key in sorted(result)]


def annotation_form(routes: list[dict]) -> str:
    blind = [{"id": r["id"], **r["data"]} for r in routes]
    data = json.dumps(blind, ensure_ascii=False).replace("<", r"\u003c")
    return (HERE / "label.html").read_text().replace("__ROUTES__", data)


async def evaluate(base: LLM, route: dict) -> dict:
    llm = base.for_run()
    data = route["data"]
    result = {}
    try:
        review = await llm.structured(
            [
                {"role": "system", "content": ROUTE_JUDGE},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
            Review,
            max_retries=1,
            max_tokens=1800,
            timeout=60,
        )
        expected = [c["number"] for c in data["criteria"]]
        if [v.criterion for v in review.verdicts] != expected:
            raise ValueError("Missing or repeated criterion")
        for v in review.verdicts:
            if (v.presence == "yes" and not v.evidence) or (v.presence == "no" and v.evidence):
                raise ValueError("Inconsistent evidence")
            if any(not 1 <= i <= len(data["stops"]) for i in v.evidence):
                raise ValueError("Unknown stop")
        result = review.model_dump()
    except (LLMError, TimeoutError, ValueError) as exc:
        # Never put provider error bodies or invalid model output into artifacts.
        result["error"] = type(exc).__name__
        if isinstance(exc, LLMError):
            result["status"] = exc.status
    usage = {**llm.usage.as_dict(), "cost_usd": llm.usage.cost_usd}
    return {**route, **result, "usage": usage}


def save(path: Path, doc: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


async def run(routes: list[dict], path: Path) -> dict:
    if settings.base_url != DEEPSEEK_URL or settings.model_name != DEEPSEEK_MODEL:
        raise ValueError("Set DEEPSEEK_API_KEY to use DeepSeek Platform")
    base = LLM.from_settings(settings)
    doc = {
        "judge": base.model,
        "prompt": digest({"prompt": ROUTE_JUDGE}),
        "started_at": datetime.now(UTC).isoformat(),
        "routes": [
            {**r, "error": "Skipped", "usage": {"cost_usd": 0, "llm_calls": 0}} for r in routes
        ],
    }
    try:
        for i, route in enumerate(routes):
            item = await evaluate(base, route)
            doc["routes"][i] = item
            save(path, doc)
            if item.get("status") in {401, 402, 403}:
                break
    finally:
        await base.client.close()
    return doc


def fraction(hits: int, total: int) -> str:
    return f"{hits}/{total} ({hits / total:.1%})" if total else "—"


def report(doc: dict, labels: dict | None = None) -> str:
    rows = doc["routes"]
    ok = [r for r in rows if "verdicts" in r]
    if labels is not None:
        sizes = {r["id"]: len(r["data"]["criteria"]) for r in rows}
        if (
            not isinstance(labels, dict)
            or not labels
            or any(
                key not in sizes
                or not isinstance(values, list)
                or len(values) != sizes[key]
                or any(v not in ANSWERS for v in values)
                for key, values in labels.items()
            )
        ):
            raise ValueError("Invalid labels or different routes")
    counts = Counter()
    diffs = []
    compared = 0
    for row in ok:
        reference = (labels or {}).get(row["id"])
        compared += int(reference is not None)
        for i, (c, v) in enumerate(zip(row["data"]["criteria"], row["verdicts"], strict=True)):
            kind, answer = c["kind"], v["presence"]
            counts[row["system"], kind, answer] += 1
            if reference is not None:
                counts[kind, "total"] += 1
                counts[kind, "match"] += int(answer == reference[i])
                if answer != reference[i]:
                    diffs.append(f"- {row['id']} · {c['topic']} · {reference[i]} / {answer}")
    cost = sum(r["usage"]["cost_usd"] for r in rows)
    calls = sum(r["usage"]["llm_calls"] for r in rows)
    lines = [
        f"# Оценка маршрутов · {doc['judge']}",
        "",
        f"Оценено {len(ok)} из {len(rows)} · вызовов {calls} · расходы ≈ ${cost:.5f}",
        "",
        "| Система | Маршруты | Интересы учтены | Неясно | Запреты нарушены | Неясно |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for system in sorted({r["system"] for r in rows}):
        n = sum(r["system"] == system for r in ok)
        cells = []
        for kind in ("interest", "avoid"):
            yes, no, unsure = [counts[system, kind, a] for a in ANSWERS]
            cells.append(fraction(yes, yes + no))
            cells.append(str(unsure))
        lines.append(f"| {system} | {n} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Доли рассчитаны по однозначным оценкам отдельных критериев.",
        "Для запрета «да» означает нарушение. Прочерк означает отсутствие данных.",
        "",
    ]
    if labels is None:
        lines.append("Ручная разметка не предоставлена. Согласие с человеком не измерено.")
    else:
        lines.append(f"Сверено с разметкой {compared} из {len(labels)} размеченных маршрутов.")
        for kind, title in [("interest", "Интересы"), ("avoid", "Запреты")]:
            score = fraction(counts[kind, "match"], counts[kind, "total"])
            lines.append(f"- {title} · точное совпадение с учётом unsure · {score}")
        if diffs:
            lines += ["", "## Расхождения (разметка / судья)", *diffs]
    for r in rows:
        if "error" in r:
            lines.append(f"- Ошибка {r['id']} · {r['error']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run"):
        command = commands.add_parser(action)
        command.add_argument("--source", type=Path, default=DEFAULT)
        command.add_argument("--out", type=Path, required=True)
    compare = commands.add_parser("report")
    compare.add_argument("results", type=Path)
    compare.add_argument("--labels", type=Path)
    args = parser.parse_args()
    if args.action == "report":
        labels = json.loads(args.labels.read_text()) if args.labels else None
        summary = report(json.loads(args.results.read_text()), labels)
        if args.labels:
            summary += f"\nФайл разметки — `{args.labels.name}`.\n"
        print(summary)
        return
    routes = cases(args.source)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / "reviews.json"
    if path.exists():
        parser.error("Use a new --out directory for each run")
    (out / "label.html").write_text(annotation_form(routes))
    if args.action == "run":
        doc = asyncio.run(run(routes, path))
        summary = report(doc)
        (out / "report.md").write_text(summary)
        print(summary)
        if any("error" in row for row in doc["routes"]):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
