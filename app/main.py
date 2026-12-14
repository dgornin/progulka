"""HTTP layer: pages, accounts, saved journeys, voice input, and the agent's work as NDJSON.

Each agent run (a new journey, or feedback on one or several saved days) runs the
pipeline in a background task that pushes AgentEvents into a queue; the response
streams them one JSON object per line, so the UI shows every tool call while the agent
is still working. The run is saved before the final `journey` event, so the journey
id in that event always points at a stored journey; `done` closes the stream with the
run's LLM usage.

The traveller's profile and recent memory facts go into every run; facts the run
learned are stored and reported in the `journey` event. The shared demo account keeps
no memory at all (_is_shared_demo).

Voice input is recorded in the browser and sent here as a short WAV: an audio-capable
LLM transcribes it (app/agent/speech.py), so it works in every browser, including
those without the Web Speech API. The recording is checked before it costs a call.

Pages are static HTML: each asks /api/me who is signed in and sends a stranger to
/login. The API enforces access on its own, and only organizers can change saved routes.

Run locally:   uvicorn app.main:app --reload
Run in Docker: docker compose up --build
"""

import asyncio
import base64
import io
import logging
import re
import time
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.types import Scope

from app.agent.clarify import InterviewExpired, Interviews
from app.agent.speech import transcribe
from app.agent.tools import tool_schemas
from app.auth import (
    AdminDep,
    StoreDep,
    UserDep,
    authenticate,
    end_session,
    hash_password,
    seed_account,
    start_session,
)
from app.config import settings
from app.db import connect, create_schema
from app.group_api import owned_group
from app.group_api import router as group_router
from app.groups import MAX_COMPANIONS
from app.limits import BUDGET_SPENT, HOUR_S, Limits, SlidingWindow
from app.llm import LLM, LLMError
from app.models import AgentEvent, Emit, Stop
from app.pipeline import (
    EMPTY_REQUEST,
    FeedbackRequest,
    Journey,
    JourneyFeedbackRequest,
    PipelineError,
    PlanRequest,
    apply_day_feedback,
    apply_journey_feedback,
    has_place,
    plan_journey,
)
from app.profile import Profile, catalog
from app.store import (
    AdminJourney,
    AdminUser,
    HistoryEntry,
    JourneyDetail,
    JourneySummary,
    MemoryOut,
    SharedRoute,
    Store,
    UserOut,
    journey_view,
    today_start,
)
from app.traces import Trace

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("progulka")
STATIC = Path(__file__).parent / "static"

MEMORY_IN_CONTEXT = 20  # newest facts the agent sees; older ones stay in the profile page
# "Today" for the brief is Moscow's date, not the server's (UTC in Docker): between
# 00:00 and 03:00 MSK the server still says yesterday. No DST, so a fixed offset.
MOSCOW = timezone(timedelta(hours=3))
LOGIN_FAILURES, LOGINS, REGISTRATIONS, AUTH_WINDOW_S = 10, 100, 20, 300.0  # per address
TRANSCRIPTIONS_PER_HOUR = 30  # per address: a minute of speech each, a few minutes of talk
# What the recorder in static/js/voice.js sends: 16 kHz mono 16-bit WAV, up to a minute.
AUDIO_RATE, MAX_AUDIO_S, MAX_AUDIO_BYTES = 16_000, 60, 2_500_000
NO_REQUEST_TEXT = "По анкете и настройкам путешествия"
JOURNEY_NOT_FOUND = "Путешествие не найдено"
DAY_NOT_FOUND = "В этом путешествии нет такого дня"
JOURNEY_BUSY = "Путешествие уже перестраивается"
TOO_MANY_ATTEMPTS = "Слишком много попыток, подождите несколько минут"
DEMO_IS_SHARED = "Демо-аккаунт общий: создайте личный аккаунт для этого действия"
EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
DEMO_PROFILE = Profile(
    home_city="Санкт-Петербург",
    interests={"architecture": 1.0, "history": 0.6, "coffee": 0.6, "street_art": 0.6},
    pace="normal",
)

limits = Limits(
    settings.rate_limit_per_hour, settings.daily_budget_usd, settings.max_concurrent_runs
)
# Password guessing and mass sign-ups (each costs a scrypt hash), counted apart: a
# classroom behind one NAT signing up at once must not lock everyone there out of
# logging in, the demo account included. Logins of either outcome have a cap of their
# own, far above a classroom's, so a script cannot spend the CPU on correct passwords.
login_failures = SlidingWindow(LOGIN_FAILURES, AUTH_WINDOW_S)
logins = SlidingWindow(LOGINS, AUTH_WINDOW_S)
registrations = SlidingWindow(REGISTRATIONS, AUTH_WINDOW_S)
transcriptions = SlidingWindow(TRANSCRIPTIONS_PER_HOUR, HOUR_S)
# Journeys with a run in progress. A second feedback or a delete is refused, not
# queued: a plain set, not per-journey locks, because nothing ever waits for a journey.
# Feedback on one day locks the whole journey: the other days' stops are what that
# run must not take, and a parallel run on another day could take the same place.
busy_journeys: set[str] = set()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # The LLM client first: without a key the app fails at startup, not on a visitor's run.
    app.state.llm = LLM.from_settings(settings)
    audio = settings.speech_settings()
    app.state.speech = (
        app.state.llm if audio is settings else LLM.from_settings(audio) if audio else None
    )
    app.state.interviews = Interviews()
    engine = connect(settings.database_url)
    await create_schema(engine)
    store = Store(engine)
    if settings.demo_email and settings.demo_password:
        await seed_account(
            store,
            settings.demo_email,
            settings.demo_password,
            "Демо",
            is_admin=False,
            profile=DEMO_PROFILE,
        )
    admin = settings.admin_email if settings.admin_email and settings.admin_password else None
    if admin:
        await seed_account(store, admin, settings.admin_password, "Администратор", is_admin=True)
    await store.sync_configured_admin(admin)
    # Every deploy restarts the app; today's budget must not start from zero again.
    limits.spend(await store.llm_cost_since(today_start()))
    app.state.store = store
    yield
    await engine.dispose()


app = FastAPI(
    title="Прогулка",
    description="LLM agent that plans a traveller's walks in an unfamiliar city, one route "
    "a day, through real places.",
    version="0.3.0",
    lifespan=lifespan,
)


class RevalidatedFiles(StaticFiles):
    """Static files the browser revalidates on every use (a 304 when unchanged): after a
    deploy every visitor gets the new scripts at once, with no build step to version them."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", RevalidatedFiles(directory=STATIC), name="static")


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """One Russian sentence instead of FastAPI's error list: the UI shows `detail` as is."""
    error = exc.errors()[0]
    if error["type"] == "value_error":  # our validators speak Russian already
        message = str(error["ctx"]["error"])
    else:
        field = ".".join(str(part) for part in error["loc"][1:] if isinstance(part, str))
        message = f"Проверьте поле «{field}»" if field else "Некорректный запрос"
    return JSONResponse(status_code=422, content={"detail": message})


# --- pages ---


def _page(name: str) -> FileResponse:
    return FileResponse(STATIC / name, headers={"Cache-Control": "no-cache"})


@app.get("/", include_in_schema=False)
async def landing() -> FileResponse:
    return _page("landing.html")


@app.get("/login", include_in_schema=False)
@app.get("/register", include_in_schema=False)
async def auth_page() -> FileResponse:
    return _page("auth.html")


@app.get("/app", include_in_schema=False)
async def cabinet() -> RedirectResponse:
    return RedirectResponse("/app/trips", status_code=307)


@app.get("/app/trips", include_in_schema=False)
async def trips_page() -> FileResponse:
    return _page("trips.html")


@app.get("/app/new", include_in_schema=False)
@app.get("/app/trips/{journey_id}", include_in_schema=False)
async def planner_page() -> FileResponse:
    return _page("planner.html")


@app.get("/app/profile", include_in_schema=False)
@app.get("/app/onboarding", include_in_schema=False)
async def profile_page() -> FileResponse:
    return _page("profile.html")


@app.get("/app/admin", include_in_schema=False)
async def admin_page() -> FileResponse:
    return _page("admin.html")


# --- public API ---


@app.get("/api/health")
async def health(request: Request) -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model": settings.model_name,
        "voice": request.app.state.speech is not None,
    }


@app.get("/api/tools")
async def tools() -> list[dict[str, Any]]:
    """The exact tool schemas the research agent receives: the model never sees our code."""
    return tool_schemas()


@app.get("/api/config")
async def config() -> dict[str, Any]:
    """The demo account, shown on the login page. Never the admin account."""
    demo = (
        {"email": settings.demo_email, "password": settings.demo_password}
        if settings.demo_email and settings.demo_password
        else None
    )
    return {"demo": demo}


@app.get("/api/catalog")
async def interest_catalog() -> dict[str, Any]:
    return catalog()


class LoginForm(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=128)


class RegisterForm(LoginForm):
    name: str

    @field_validator("email")
    @classmethod
    def _email(cls, value: str) -> str:
        value = value.strip().lower()
        if not EMAIL.fullmatch(value):
            raise ValueError("Укажите настоящую почту")
        return value

    @field_validator("password")
    @classmethod
    def _password(cls, value: str) -> str:
        if len(value) < 8:
            raise ValueError("Пароль должен быть не короче 8 символов")
        return value

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        value = " ".join(value.split())
        if not 1 <= len(value) <= 60:
            raise ValueError("Укажите имя, до 60 символов")
        return value


@app.post("/api/auth/register", status_code=201)
async def register(
    form: RegisterForm, request: Request, response: Response, store: StoreDep
) -> dict[str, UserOut]:
    client = _client(request)
    if registrations.full(client):
        raise HTTPException(status_code=429, detail=TOO_MANY_ATTEMPTS)
    registrations.add(client)
    user = await store.create_user(form.email, await hash_password(form.password), form.name)
    if user is None:
        raise HTTPException(status_code=409, detail="Эта почта уже зарегистрирована, войдите")
    await start_session(store, response, user.id, settings.cookie_secure)
    return {"user": user}


@app.post("/api/auth/login")
async def login(
    form: LoginForm, request: Request, response: Response, store: StoreDep
) -> dict[str, UserOut]:
    client = _client(request)
    if login_failures.full(client) or logins.full(client):
        raise HTTPException(status_code=429, detail=TOO_MANY_ATTEMPTS)
    # Counted as a failure until the password checks out: parallel guesses are all
    # still hashing when the next one arrives, and must not all pass the check above.
    login_failures.add(client)
    logins.add(client)
    user = await authenticate(store, form.email, form.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Неверная почта или пароль")
    login_failures.undo(client)
    await start_session(store, response, user.id, settings.cookie_secure)
    return {"user": user}


@app.post("/api/auth/logout", status_code=204)
async def logout(request: Request, store: StoreDep) -> Response:
    response = Response(status_code=204)
    await end_session(store, request, response, settings.cookie_secure)
    return response


# --- the signed-in traveller ---


class Account(UserOut):
    """The signed-in user as the pages see it: `is_demo` lets them show the shared demo
    account read-only instead of offering the controls the API refuses it (403)."""

    is_demo: bool


@app.get("/api/me")
async def me(user: UserDep) -> dict[str, Account]:
    return {"user": Account(**user.model_dump(), is_demo=_is_shared_demo(user))}


@app.get("/api/profile")
async def get_profile(user: UserDep, store: StoreDep) -> Profile:
    return await store.get_profile(user.id)


@app.put("/api/profile")
async def put_profile(profile: Profile, user: UserDep, store: StoreDep) -> Profile:
    _refuse_on_shared_demo(user)
    return await store.put_profile(user.id, profile)


@app.get("/api/memory")
async def memory(user: UserDep, store: StoreDep) -> list[MemoryOut]:
    return await store.list_memory(user.id)


@app.delete("/api/memory/{fact_id}", status_code=204)
async def forget(fact_id: int, user: UserDep, store: StoreDep) -> Response:
    _refuse_on_shared_demo(user)
    if not await store.delete_memory(user.id, fact_id):
        raise HTTPException(status_code=404, detail="Такого факта нет")
    return Response(status_code=204)


@app.get("/api/journeys")
async def journeys(user: UserDep, store: StoreDep) -> list[JourneySummary]:
    return await store.list_journeys(user.id)


@app.get("/api/journeys/{journey_id}")
async def journey(journey_id: str, user: UserDep, store: StoreDep) -> JourneyDetail | SharedRoute:
    detail = await store.get_journey(user.id, journey_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=JOURNEY_NOT_FOUND)
    return detail


@app.delete("/api/journeys/{journey_id}", status_code=204)
async def delete_journey(journey_id: str, user: UserDep, store: StoreDep) -> Response:
    _refuse_on_shared_demo(user)
    if journey_id in busy_journeys:
        raise HTTPException(status_code=409, detail=JOURNEY_BUSY)
    if not await store.delete_journey(user.id, journey_id):
        raise HTTPException(status_code=404, detail=JOURNEY_NOT_FOUND)
    return Response(status_code=204)


class TranscribeRequest(BaseModel):
    audio: str  # base64 of a WAV file


@app.post("/api/transcribe")
async def transcribe_speech(
    body: TranscribeRequest, request: Request, user: UserDep
) -> dict[str, str]:
    """Voice input: a recording in, its transcript out, for the request or feedback box."""
    client = _client(request)
    if request.app.state.speech is None:
        raise HTTPException(503, "Голосовой ввод не настроен. Введите запрос текстом.")
    counted = not user.is_admin  # the admin is exempt, as from the run limits (limits.py)
    if counted and transcriptions.full(client):
        raise HTTPException(
            status_code=429,
            detail=f"Не больше {TRANSCRIPTIONS_PER_HOUR} голосовых вводов в час с одного адреса",
        )
    if counted and limits.out_of_budget():
        raise HTTPException(status_code=429, detail=BUDGET_SPENT)
    _check_recording(body.audio)
    if counted:
        transcriptions.add(client)
    llm: LLM = request.app.state.speech.for_run()
    trace = Trace(user.id, "voice", llm, model=settings.stt_model)
    try:
        text, cost_usd = await transcribe(llm, body.audio)
        llm.usage.cost_usd = cost_usd
        trace.status = "finished"
    except PipelineError as e:
        trace.status = "pipeline_error"
        raise HTTPException(status_code=502, detail=str(e)) from e
    except Exception:
        trace.status = "error"
        raise
    finally:
        limits.spend(llm.usage.cost_usd)
        await request.app.state.store.traces.save(trace)
    return {"text": text}


def _check_recording(audio: str) -> None:
    """Refuse what the recorder never sends before it costs an LLM call: too long or too
    big (413); not base64, not 16 kHz mono 16-bit WAV, or empty (422)."""
    too_long = HTTPException(status_code=413, detail="Запись длиннее минуты")
    if len(audio) > (MAX_AUDIO_BYTES + 2) // 3 * 4:  # base64 of MAX_AUDIO_BYTES
        raise too_long
    try:
        with wave.open(io.BytesIO(base64.b64decode(audio, validate=True))) as wav:
            frames = wav.getnframes()
            pcm = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate())
    # base64's binascii.Error is a ValueError; wave raises a bare RuntimeError for a
    # chunk whose size runs past the file.
    except (ValueError, wave.Error, EOFError, RuntimeError) as e:
        raise HTTPException(status_code=422, detail="Запись не похожа на WAV") from e
    if pcm != (1, 2, AUDIO_RATE):
        raise HTTPException(status_code=422, detail="Нужна запись WAV 16 кГц, моно, 16 бит")
    if not frames:
        raise HTTPException(status_code=422, detail="Запись пустая")
    if frames > MAX_AUDIO_S * AUDIO_RATE:
        raise too_long


# --- admin ---


@app.get("/api/admin/stats")
async def admin_stats(_admin: AdminDep, store: StoreDep) -> dict[str, Any]:
    return {
        **await store.totals(),
        "limits": {
            "per_hour": limits.per_hour,
            "daily_budget_usd": limits.daily_budget_usd,
            "max_concurrent": limits.max_concurrent,
            "running": limits.running,
        },
    }


@app.get("/api/admin/users", response_model_exclude_none=True)
async def admin_users(_admin: AdminDep, store: StoreDep) -> list[AdminUser]:
    return await store.admin_users()


@app.get("/api/admin/trips")
async def admin_journeys(_admin: AdminDep, store: StoreDep) -> list[AdminJourney]:
    """The newest journeys; the path says trips, like the cabinet's /app/trips."""
    return await store.admin_journeys()


@app.get("/api/admin/traces")
async def admin_traces(
    _admin: AdminDep, store: StoreDep, user_id: int | None = None, before: int | None = None
) -> dict:
    return await store.traces.page(user_id, before)


@app.get("/api/admin/traces/{span_id}")
async def admin_trace(span_id: int, _admin: AdminDep, store: StoreDep) -> list[dict]:
    events = await store.traces.events(span_id)
    if events is None:
        raise HTTPException(404, "Запуск не найден")
    return events


class InterviewRequest(PlanRequest, extra="forbid"):
    """A malformed answer must never be treated as a fresh interview."""


class Answer(BaseModel, extra="forbid"):
    handle: str = Field(max_length=64)
    answer: str = Field("", max_length=500)


# Like speech, an optional preflight spends the daily budget but no route slot
# or hourly route allowance, especially while the human is thinking.
interview_calls = SlidingWindow(30, HOUR_S)


@app.post("/api/clarify")
async def clarify(
    req: InterviewRequest | Answer, request: Request, user: UserDep, store: StoreDep
) -> dict:
    client = _client(request)
    if not user.is_admin:
        if limits.out_of_budget():
            raise HTTPException(429, BUDGET_SPENT)
        if interview_calls.full(client):
            raise HTTPException(429, "Слишком много уточнений. Можно построить без вопросов.")
        interview_calls.add(client)
    llm = request.app.state.llm.for_run()
    interviews = request.app.state.interviews
    trace = Trace(user.id, "clarify", llm)
    try:
        if isinstance(req, Answer):
            result = await interviews.answer(user.id, llm, req.handle, req.answer)
        else:
            profile = await store.get_profile(user.id)
            data = req.model_dump(mode="json", exclude={"clarifications"}, exclude_none=True)
            data["profile"] = profile.model_dump(exclude={"diet", "about"}, exclude_none=True)
            result = await interviews.start(user.id, llm, data)
        trace.trace_id = result["trace_id"]
        trace.status = "question" if "handle" in result else "finished"
        return result
    except InterviewExpired as e:
        trace.status = "expired"
        raise HTTPException(404, str(e)) from e
    except Exception:
        trace.status = "error"
        raise
    finally:
        limits.spend(llm.usage.cost_usd)
        await store.traces.save(trace)


# --- agent runs ---


@dataclass
class Outcome:
    journey: Journey
    reply: str | None
    learned: list[str]  # facts that were new to the traveller's memory


Job = Callable[[LLM, Emit, Trace], Awaitable[Outcome]]


class PlanningForm(PlanRequest):
    trace_id: str | None = Field(None, pattern=r"^[a-f0-9]{32}$", exclude=True)
    group_id: str | None = Field(None, pattern=r"^[a-f0-9]{32}$")


@app.post("/api/plan")
async def plan(
    req: PlanningForm, request: Request, user: UserDep, store: StoreDep
) -> StreamingResponse:
    draft_lock = f"group:{req.group_id}" if req.group_id else None
    if req.group_id:
        _refuse_on_shared_demo(user)
        group = await owned_group(store, user.id, req.group_id)
        if group.journey_id:
            raise HTTPException(409, "В этой группе уже есть путешествие")
        req._wishes = group.wishes
    profile, facts = await _traveller(store, user)
    # Refused here, not inside the stream: an empty form must not use up an hourly run.
    if not has_place(req, profile):
        raise HTTPException(status_code=422, detail=EMPTY_REQUEST)

    async def job(llm: LLM, emit: Emit, trace: Trace) -> Outcome:
        today = settings.today or datetime.now(MOSCOW).date()
        journey = await plan_journey(req, llm, emit, today=today, profile=profile, memory=facts)
        entry = HistoryEntry(
            kind="plan",
            text=req.request
            or " · ".join(pair.answer for pair in req.clarifications)
            or NO_REQUEST_TEXT,
            clarifications=req.clarifications,
            cost_usd=llm.usage.cost_usd,
        )
        try:
            await store.create_journey(
                user.id, journey, req.request, req.preferences, entry, group_id=req.group_id
            )
        except LookupError as e:
            raise PipelineError(str(e)) from e
        trace.journey_id = journey.id
        trace.accounted = True
        # A fact points at the day it was learned on; the request of a journey speaks
        # for all its days, so its facts point at the first.
        learned = await _remember(store, user, journey.learned, journey.days[0].id)
        return Outcome(journey, None, learned)

    if draft_lock:
        if draft_lock in busy_journeys:
            raise HTTPException(409, "Группа уже строит маршрут")
        busy_journeys.add(draft_lock)
    try:
        return _stream(
            job,
            request,
            user,
            "group_plan" if draft_lock else "plan",
            lock=draft_lock,
            interview_id=req.trace_id,
        )
    except BaseException:
        if draft_lock:
            busy_journeys.discard(draft_lock)
        raise


@app.post("/api/journeys/{journey_id}/days/{index}/feedback")
async def feedback(
    journey_id: str,
    index: int,
    req: FeedbackRequest,
    request: Request,
    user: UserDep,
    store: StoreDep,
) -> StreamingResponse:
    return await _feedback_response(journey_id, index, req, request, user, store)


@app.post("/api/journeys/{journey_id}/feedback")
async def journey_feedback(
    journey_id: str,
    req: JourneyFeedbackRequest,
    request: Request,
    user: UserDep,
    store: StoreDep,
) -> StreamingResponse:
    return await _feedback_response(journey_id, None, req, request, user, store)


class GroupEdit(BaseModel):
    # The organizer must have seen the wishes they send to the agent.
    wishes: list[str] = Field(min_length=1, max_length=MAX_COMPANIONS)


@app.post("/api/groups/{gid}/replan")
async def replan_group(
    gid: str, req: GroupEdit, request: Request, user: UserDep, store: StoreDep
) -> StreamingResponse:
    _refuse_on_shared_demo(user)
    group = await owned_group(store, user.id, gid)
    if not group.journey_id or group.wishes != req.wishes:
        raise HTTPException(409, "Пожелания изменились. Обновите группу и проверьте их ещё раз.")
    text = "Учти пожелания попутчиков, по возможности найди компромисс.\n" + "\n".join(
        f"• {wish}" for wish in group.wishes
    )
    return await _feedback_response(
        group.journey_id,
        None,
        JourneyFeedbackRequest(feedback=text),
        request,
        user,
        store,
        group_edit=True,
    )


async def _feedback_response(
    journey_id: str,
    index: int | None,
    req: FeedbackRequest | JourneyFeedbackRequest,
    request: Request,
    user: UserOut,
    store: Store,
    *,
    group_edit: bool = False,
) -> StreamingResponse:
    # Taken before the first await: a second request must not load the state this run
    # is about to replace and then overwrite its result. The run frees the journey when
    # it ends; until the run starts, this handler frees it on any failure.
    if journey_id in busy_journeys:
        raise HTTPException(status_code=409, detail=JOURNEY_BUSY)
    busy_journeys.add(journey_id)
    try:
        # From the database, not process memory: a journey from last week, or from
        # before a restart, is continued exactly where its last run stopped.
        journey = await store.load_journey(user.id, journey_id)
        if journey is None:
            raise HTTPException(status_code=404, detail=JOURNEY_NOT_FOUND)
        if index is not None and not 0 <= index < len(journey.days):
            raise HTTPException(status_code=404, detail=DAY_NOT_FOUND)
        if group_edit and len(journey.days) == 1:
            index = 0
            req = FeedbackRequest(feedback=req.feedback)
        day = journey.days[index if index is not None else 0]
        stops = day.plan.stops if day.plan else []
        # «Убрать» from a stale tab, for a stop an earlier run already removed: nothing
        # to do, and refused before it uses up a run.
        if (
            isinstance(req, FeedbackRequest)
            and not req.feedback.strip()
            and not any(stop.place.id in req.exclude_place_ids for stop in stops)
        ):
            raise HTTPException(status_code=409, detail="Этого места уже нет в маршруте")
        # A companion's words must not become facts about the organizer.
        profile, facts = (None, None) if group_edit else await _traveller(store, user)
        text = _feedback_text(req, stops) if isinstance(req, FeedbackRequest) else req.feedback

        async def job(llm: LLM, emit: Emit, trace: Trace) -> Outcome:
            changed = []
            if index is None:
                updated, reply, changed = await apply_journey_feedback(
                    journey, req, llm, emit, profile=profile, memory=facts
                )
            else:
                updated, reply = await apply_day_feedback(
                    journey, index, req, llm, emit, profile=profile, memory=facts
                )
            entry = HistoryEntry(
                kind="feedback",
                day=index,
                days=changed,
                text=text,
                reply=reply,
                cost_usd=llm.usage.cost_usd,
            )
            await store.update_journey(user.id, updated, entry)
            trace.accounted = True
            learned = (
                []
                if group_edit
                else await _remember(
                    store, user, updated.learned, updated.days[index if index is not None else 0].id
                )
            )
            return Outcome(updated, reply, learned)

        kind = "group_replan" if group_edit else "feedback" if index is None else "day_feedback"
        return _stream(job, request, user, kind, lock=journey_id, journey_id=journey_id)
    except BaseException:
        busy_journeys.discard(journey_id)
        raise


def _is_shared_demo(user: UserOut) -> bool:
    """The demo account's password is public (GET /api/config): whatever one visitor
    leaves in it, every later visitor gets. Every rule for it asks here: no deleting and
    no questionnaire (_refuse_on_shared_demo), no memory read or written (_traveller,
    _remember), and the pages learn it from GET /api/me."""
    demo = settings.demo_email.strip().lower() if settings.demo_password else ""
    return bool(demo) and user.email == demo


def _refuse_on_shared_demo(user: UserOut) -> None:
    """Refuse what the shared demo may not do: deleting, and writing the questionnaire,
    whose notes reach the agent's prompts. Planning and feedback still work in it, and a
    restart resets its profile, memory and journeys (auth.seed_account)."""
    if _is_shared_demo(user):
        raise HTTPException(status_code=403, detail=DEMO_IS_SHARED)


def _personal_account(user: UserDep) -> None:
    _refuse_on_shared_demo(user)


app.include_router(group_router, dependencies=[Depends(_personal_account)])


async def _traveller(store: Store, user: UserOut) -> tuple[Profile, list[str] | None]:
    """The profile and the newest memory facts a run gets. The shared demo gets None, not
    its empty memory: to the pipeline that means "the caller keeps no memory", so the run
    makes no extraction call and learns nothing from a stranger's words (plan_journey)."""
    if _is_shared_demo(user):
        memory = None
    else:
        memory = await store.memory_texts(user.id, MEMORY_IN_CONTEXT)
    return await store.get_profile(user.id), memory


async def _remember(store: Store, user: UserOut, facts: list[str], day_id: str) -> list[str]:
    """Store what a run learned; the facts that were new are what the `journey` event
    reports. Never for the shared demo, whatever the pipeline returned: a fact one
    visitor's request taught it would reach the next stranger's agent as their own."""
    if _is_shared_demo(user):
        return []
    return await store.add_memory(user.id, facts, source_trip_id=day_id)


def _feedback_text(req: FeedbackRequest, stops: list[Stop]) -> str:
    """The history line of a feedback run; the «Убрать» button sends no text, only ids."""
    if text := req.feedback.strip():
        return text
    names = [stop.place.name for stop in stops if stop.place.id in req.exclude_place_ids]
    return "Убрать: " + ", ".join(names)


def _client(request: Request) -> str:
    # Behind the reverse proxy uvicorn runs with --proxy-headers, so this is the visitor.
    return request.client.host if request.client else "unknown"


def _stream(
    job: Job,
    request: Request,
    user: UserOut,
    kind: str,
    *,
    lock: str | None,
    journey_id: str | None = None,
    interview_id: str | None = None,
) -> StreamingResponse:
    """Start the run in the background and stream its events; it frees `lock` at the end."""
    refusal = limits.admit(_client(request), exempt=user.is_admin)
    if refusal:
        raise HTTPException(status_code=429, detail=refusal)
    llm: LLM = request.app.state.llm.for_run()
    trace = Trace(user.id, kind, llm, journey_id, interview_id=interview_id)
    queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

    async def emit(event: AgentEvent) -> None:
        trace.record(event)
        await queue.put(event)

    async def run() -> None:
        started = time.monotonic()
        try:
            outcome = await job(llm, emit, trace)
            data: dict[str, Any] = {
                "journey_id": outcome.journey.id,
                "journey": journey_view(outcome.journey).model_dump(mode="json"),
                "usage": llm.usage.as_dict(),
                "reply": outcome.reply,
                "learned": outcome.learned,
            }
            trace.status = "finished"
            await emit(AgentEvent(type="journey", data=data))
        except PipelineError as e:
            trace.status = "pipeline_error"
            await emit(AgentEvent(type="error", data={"message": str(e)}))
        except LLMError as e:
            trace.status = "llm_error"
            await emit(AgentEvent(type="error", data={"message": f"Ошибка LLM-провайдера: {e}"}))
        except Exception:
            trace.status = "error"
            log.exception("pipeline failed")
            await emit(AgentEvent(type="error", data={"message": "Внутренняя ошибка, см. логи"}))
        finally:
            limits.release(llm.usage.cost_usd)
            try:
                await asyncio.shield(request.app.state.store.traces.save(trace))
            finally:
                if lock:
                    busy_journeys.discard(lock)
            elapsed = round(time.monotonic() - started, 1)
            await emit(
                AgentEvent(type="done", data={"usage": llm.usage.as_dict(), "elapsed_s": elapsed})
            )
            await queue.put(None)

    # Started here, not in lines(): the run releases its limit slot in its finally, so
    # it must run even if the client leaves before the first byte is streamed.
    task = asyncio.create_task(run())

    async def lines() -> AsyncIterator[str]:
        try:
            while (event := await queue.get()) is not None:
                yield event.model_dump_json() + "\n"
        finally:
            # The client went away: stop spending tokens on a plan nobody will see.
            task.cancel()

    return StreamingResponse(lines(), media_type="application/x-ndjson")
