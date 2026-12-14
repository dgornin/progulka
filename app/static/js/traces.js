import { api } from "./api.js";
import { h } from "./ui.js";

const kinds = {
  plan: "Планирование", group_plan: "План группы", group_replan: "Правки группы",
  day_feedback: "Правки дня", feedback: "Правки поездки", clarify: "Уточнение", voice: "Голос",
};
const states = {
  finished: "Завершён", question: "Задан вопрос", expired: "Уточнение устарело",
  cancelled: "Прерван", error: "Внутренняя ошибка", pipeline_error: "Ошибка обработки",
  llm_error: "Ошибка модели", max_steps: "Лимит шагов", time_budget: "Лимит времени",
  no_tool_calls: "Нет вызовов инструментов", repeated_action: "Повтор действия",
};
const stages = {
  brief: "Разбор запроса", weather: "Город и погода", outline: "План по дням",
  research: "Поиск мест", synthesize: "Распределение мест", optimize: "Порядок обхода",
  route: "Пешеходный маршрут", validate: "Проверка", repair: "Исправление",
  write: "Описания", feedback: "Правки", memory: "Память",
};

// Some calls cost less than a cent. Keep six decimals without trailing zeroes.
const cost = value => "$" + Number(value.toFixed(6));
const seconds = ms => (ms < 1000 ? ms + " мс" : (ms / 1000).toFixed(2) + " с");
const usageText = usage => [
  "Вызовов " + usage.llm_calls, "Из кеша " + usage.cached_calls,
  "Токенов на входе " + usage.prompt_tokens, "На выходе " + usage.completion_tokens,
].join(" · ");

function timing(item) {
  if (item.elapsed_ms == null) return null;
  return h("span", { class: "num trace-metrics" },
    h("span", {}, seconds(item.elapsed_ms)), h("span", {}, cost(item.cost_usd)));
}

function spanRow(span, index) {
  let label = kinds[span.kind];
  if (span.kind === "clarify") {
    if (span.status === "question") label = "Вопрос " + (index + 1);
    if (span.status === "finished") label = index ? "Завершение уточнений" : "Проверка запроса";
  }
  return h("div", { class: "trace-span" },
    h("div", { class: "trace-line" }, h("strong", {}, label || span.kind),
      h("span", {}, states[span.status] || span.status), timing(span)),
    h("p", { class: "muted" }, usageText(span.usage)));
}

// Day agents run concurrently. Match stage boundaries within each day, not
// with the most recent start in the stream. Older events may lack timings.
function timeline(events) {
  const rows = [];
  const active = new Map();
  for (const e of events) {
    const key = e.day ?? "trip";
    const stack = active.get(key) ?? [];
    active.set(key, stack);
    if (e.type === "stage" && e.status === "done") {
      const i = stack.findLastIndex(row => row.event.name === e.name);
      if (i >= 0) {
        const [row] = stack.splice(i, 1);
        row.end = e;
        continue;
      }
    }
    const row = { event: e, children: [] };
    (stack.at(-1)?.children ?? rows).push(row);
    if (e.type === "stage" && e.status === "start") stack.push(row);
  }
  return h("ol", { class: "trace-events" }, rows.map(eventRow));
}

function eventRow({ event: e, end, children }) {
  const result = end ?? e;
  const who = e.day != null ? "День " + (e.day + 1) : e.planner ? "Планировщик" : "Поездка";
  let label = "Предупреждение";
  if (e.type === "stage") {
    const status = result.reason ? states[result.reason] : result.status === "start" ? "Без завершения" : "Готово";
    label = [stages[e.name] || e.name, status, result.steps != null && "Шагов " + result.steps,
      result.fallback && "Переход к сборке по правилам"].filter(Boolean).join(" · ");
  } else if (e.type.startsWith("tool_")) {
    const status = e.type === "tool_call" ? "Вызов" : e.error ? "Ошибка" : "Ответ";
    label = [e.step && "Шаг " + e.step, e.name, status, e.count != null && "Найдено " + e.count]
      .filter(Boolean).join(" · ");
  }
  const alert = e.error || e.type === "warning" || (result.reason && result.reason !== "finished");
  const content = h("div", { class: "trace-line" + (alert ? " trace-alert" : "") },
    h("span", { class: "num" }, "+" + (e.ms / 1000).toFixed(2) + " с"),
    h("span", {}, who + " · " + label), timing(result));
  return h("li", {}, children.length
    ? h("details", {}, h("summary", {}, content), h("ol", {}, children.map(eventRow)))
    : content);
}

function run(row) {
  const details = h("div", { class: "trace-detail" });
  const state = ["finished", "question"].includes(row.status) ? "is-ok" : "is-alert";
  const spans = row.spans ?? [row];
  const entry = h("details", { class: "trace-entry" },
    h("summary", {},
      h("span", {}, new Date(row.finished_at).toLocaleString("ru-RU")),
      h("strong", {}, kinds[row.kind] || row.kind), h("span", {}, row.email),
      h("span", { class: "tag " + state }, states[row.status] || row.status),
      h("span", { class: "num", title: "Время работы сервера без ожидания ответов" }, seconds(row.elapsed_ms)),
      h("span", { class: "num" }, cost(row.cost_usd))),
    h("p", { class: "trace-info" }, [
      "Трейс " + (row.trace_id ?? row.id), row.model, usageText(row.usage),
      row.journey_id && "Поездка " + row.journey_id,
    ].filter(Boolean).join(" · ")),
    h("div", { class: "trace-tree" }, spans.map(spanRow), details));
  entry.addEventListener("toggle", async () => {
    if (!entry.open || details.dataset.loaded || ["clarify", "voice"].includes(row.kind)) return;
    details.dataset.loaded = "1";
    details.textContent = "Загружаю шаги…";
    try {
      // Only the final planning span emits pipeline events.
      const events = await api(`/api/admin/traces/${row.id}`);
      details.replaceChildren(events.length ? timeline(events) : "Нет отдельных этапов.");
      if (row.omitted) details.append("Пропущено событий из-за лимита " + row.omitted);
    } catch (error) {
      delete details.dataset.loaded;
      details.textContent = error.message + " Закройте и откройте запуск ещё раз.";
    }
  });
  return entry;
}

export function traces(users) {
  const filter = h("select", { class: "input", "aria-label": "Запуски пользователя" },
    h("option", { value: "" }, "Все пользователи"),
    users.map(user => h("option", { value: user.id }, user.email)));
  const list = h("div", { class: "card trace-list" });
  const message = h("p", { class: "muted", role: "status" });
  const more = h("button", { class: "btn btn-sm", hidden: true }, "Показать ещё");
  let cursor;
  let version = 0;
  async function load(before) {
    const current = ++version;
    if (!before) list.replaceChildren();
    message.textContent = "Загружаю запуски…";
    more.hidden = true;
    const params = new URLSearchParams();
    if (filter.value) params.set("user_id", filter.value);
    if (before) params.set("before", before);
    try {
      const page = await api("/api/admin/traces?" + params);
      if (current !== version) return;
      list.append(...page.items.map(run));
      cursor = page.before;
      more.textContent = "Показать ещё";
      more.hidden = !cursor;
      message.textContent = list.childElementCount ? "" : "Пока нет запусков.";
    } catch (error) {
      if (current !== version) return;
      message.textContent = error.message;
      cursor = before;
      more.hidden = false;
      more.textContent = "Повторить";
    }
  }
  filter.addEventListener("change", () => load());
  more.addEventListener("click", () => load(cursor));
  load();
  return h("section", { class: "admin-section trace-section" },
    h("div", { class: "trace-head" }, h("h2", { class: "subtitle" }, "Запуски агентов"), filter),
    list, message, more);
}
