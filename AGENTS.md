# AGENTS.md

Progulka plans a walking route for each day of a 1–7 day trip in an unfamiliar city, from
real places (OpenStreetMap, Wikipedia, Wikivoyage). Orchestrator-workers with a synthesizer:
an outline LLM step splits the trip into days, per-day ReAct agents research in parallel,
a trip-planner ReAct agent gives their pooled finds to the days (2+ days; its tools run the
real optimizer and validator), deterministic code orders and validates the stops.
The HTTP API uses FastAPI and SQLite. The UI is vanilla JavaScript.
See README.md for architecture and docs/planning.md for the two-account walkthrough.

## Where things are
- `app/main.py`, `auth.py`, `limits.py`: HTTP pages and API, accounts and sessions, public-deploy limits.
- `app/db.py` and `app/store.py` persist accounts, sessions, trips, groups and memory.
- `app/traces.py` persists allowlisted event metadata for `/app/admin`. Keep prompts, raw
  event bodies, tool arguments, exception text and personal data out of timelines.
  Journey history already bills successful runs. Only add uncovered trace costs.
- `eval/judge.py` evaluates saved routes with DeepSeek and compares labels from the
  blind HTML form. Only `run` spends money. Keep labels and predictions independent.
- `app/group_api.py` exposes invitations and membership. `app/groups.py` implements
  visibility, one-use links and wishes. `app/main.py` runs the group replan stream.
- `app/pipeline.py`, `personalization.py`, `profile.py`, `models.py`: the fixed pipeline,
  brief merging (code, not LLM), questionnaire, domain models.
- `app/agent/`: every step where the LLM works (brief, outline, researcher + tools, trip
  planner, writer, replanner, memory, speech); all system prompts are in `prompts.py`.
  `clarify.py` pauses a separate LangGraph interview before planning, using in-memory checkpoints.
  `graph.py` is the shared LangGraph loop for the researcher and the trip planner.
  `planner.py` is the synthesizer of a trip of several days; whenever it does not finish,
  `pipeline.py` assembles the days by code, which is also all that runs with
  `TRIP_PLANNER_AGENT=0` (the eval's ablation: `eval/results/<model>-noplanner.*`).
- `app/planning/`: deterministic optimizer, validator, opening hours, walking geometry and routing.
- `app/sources/`: open-data clients; all HTTP goes through `sources/http.py` (User-Agent, cache, retries).
  `sources/wikidata.py` scores how well known a found place is (Wikipedia views, Wikidata sitelinks).
- `app/llm.py` wraps the LangChain chat model. `app/config.py` selects `deepseek-flash`
  with `DEEPSEEK_API_KEY`. Voice needs a separate OpenRouter key in this mode.
- `app/static/js/` contains the interface. `trips.js` handles pending groups and joining,
  `group.js` manages the roster, and `planner.js` connects it to `clarify.js` and the map.
- `tests/` runs offline. `eval/` compares the agent with baselines using the provider.
- `.github/workflows/ci.yml` runs checks. The manual **Deploy to Production** workflow
  in `.github/workflows/deploy.yml` runs only on `main`. It passes the key to
  `deploy/activate.sh` over SSH. Compose starts the app behind Caddy.

## Shared planning and follow-up questions
- `POST /api/clarify` accepts a form without the group id or a single-use answer handle.
  LangGraph keeps the interview in process memory for up to 15 minutes per question.
  The client submits the completed answers and optional `group_id` to `POST /api/plan`.
- `planning_groups` and `companions` persist across restarts. A group can start as a
  draft or reference an existing journey. Attach a draft in the same transaction that
  saves the first successful plan. Only the organizer can change or delete the route.
- Require personal accounts. Keep invitation tokens in URL fragments and JSON bodies.
  Only the hash is persisted. Each group has one active invitation, valid for 48 hours
  and consumed atomically on join. The roster allows up to six companions.
- Guests read the restricted `SharedRoute` from `Store.get_journey`. Keep full research
  state, history, answers, profile notes and personalized writer copy private.
  `Store.load_journey` is the owner-only path for edits.
- Resolve wishes from authenticated membership. The initial brief receives anonymous
  wishes separately from the organizer's request. The group replan endpoint validates
  the reviewed list before invoking the day or trip feedback path. Neither answers nor
  companion wishes belong in personal memory.
- Cover two accounts, non-members, shared demo restrictions, revoked links, stale wishes
  and owner-only edits in offline tests. Use separate browser profiles for UI checks.

## Commands
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -q                                      # offline: no key, no network
.venv/bin/ruff check app tests eval && .venv/bin/ruff format --check app tests eval
.venv/bin/uvicorn app.main:app --reload                  # http://localhost:8000
docker compose up --build                                # the same app in the production image
.venv/bin/python -m eval.judge prepare --out .data/review  # offline annotation form
.venv/bin/python -m eval.run_eval [--model M] [--only id,id]   # calls the provider: costs money
```

## Conventions
- Docstrings and comments explain why: the design decision or the failure behind it, not what the code does.
- No dead code, no commented-out code, no abandoned drafts: every file must justify itself.
- UI text and API error messages are Russian. Code, comments, docstrings and system prompts are
  English (models follow English instructions best); the texts the traveller reads are generated
  in the brief's language.
- Python 3.12, line length 100 (`ruff.toml`). Dependencies are pinned with `==`; a bump is a deliberate
  edit of `requirements*.txt` followed by `pip install -r requirements-dev.txt` and the full suite.
- Tests are offline. HTTP sources replay recorded answers from `tests/fixtures/` through a fake of
  the shared client's `get_json`/`post_form_json` (the client itself runs on an httpx `MockTransport`);
  the LLM is `FakeLLM` in `tests/test_agent.py`, which returns scripted replies. Never call the provider
  or the network from a test, and never record a fixture that contains a key or a visitor's data.
- Configuration comes only from the environment (`app/config.py`); `.env` is gitignored and never
  committed. A new variable goes into `config.py`, `.env.example` and the README table together.
- `LLM_REPLAY` (`app/llm.py`) set to `1` caches eligible responses under `$CACHE_DIR/llm/`
  using a request hash. DeepSeek uses a separate provider subdirectory. The adapter
  reads matching responses from disk. A miss logs "LLM replay miss", calls the provider
  and records the answer. The default `0` disables the model replay cache. SQLite still
  stores journeys, history and wishes. Voice transcription is never cached.
  A change to a prompt, tool schema, source answer, wish or date changes the cache key.
  Pin `TODAY=YYYY-MM-DD` for demo replay. Keep tests offline with scripted models.

## Definition of done
- `ruff check app tests eval`, `ruff format --check app tests eval` and `pytest -q` are green
  (CI runs the same three).
- New behaviour has an offline test; docstrings and comments describe the new behaviour.
- Update README.md when behaviour, the API, environment variables or commands change.
  Keep docs/planning.md in sync with group access rules and the interview protocol.
- UI and LLM-facing changes are also run and looked at: green tests are not the same as correct.

## Do not
- Read, print, edit or commit `.env`, or put any key into code, fixtures, logs or cache files you add.
- Change the demo/admin seeding (`lifespan` in `app/main.py`, `auth.seed_account`, `DEMO_*`/`ADMIN_*`)
  unless the task is about the accounts.
- Add a framework or dependency (agent framework, ORM layer, JS build step) without a written reason.
- Make live LLM calls or run `eval/` unless the human asks: both spend the API key.
- Commit or push unless the human asks: the human reviews and commits.

This file is advice; the deterministic gate is CI (`.github/workflows/ci.yml`).
