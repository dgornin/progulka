import { api } from "./api.js";
import { h, usd } from "./ui.js";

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

function eventRow(e) {
  const who = e.day != null ? "День " + (e.day + 1) : e.planner ? "Планировщик" : "Поездка";
  let label = "Предупреждение";
  if (e.type === "stage") {
    const status = e.reason ? states[e.reason] : e.status === "start" ? "Начало" : "Готово";
    label = [stages[e.name] || e.name, status, e.steps != null && "Шагов " + e.steps,
      e.fallback && "Переход к сборке по правилам"].filter(Boolean).join(" · ");
  } else if (e.type.startsWith("tool_")) {
    const status = e.type === "tool_call" ? "Вызов" : e.error ? "Ошибка" : "Ответ";
    label = [e.step && "Шаг " + e.step, e.name, status, e.count != null && "Найдено " + e.count]
      .filter(Boolean).join(" · ");
  }
  const alert = e.error || e.type === "warning" || (e.reason && e.reason !== "finished");
  return h("li", { class: alert ? "trace-alert" : "" },
    h("span", { class: "num" }, "+" + (e.ms / 1000).toFixed(2) + " с"),
    h("span", {}, who), h("span", {}, label));
}

function run(row) {
  const { usage } = row;
  const details = h("div", { class: "trace-detail" });
  const state = ["finished", "question"].includes(row.status) ? "is-ok" : "is-alert";
  const entry = h("details", { class: "trace-entry" },
    h("summary", {},
      h("span", {}, new Date(row.finished_at).toLocaleString("ru-RU")),
      h("strong", {}, kinds[row.kind] || row.kind), h("span", {}, row.email),
      h("span", { class: "tag " + state }, states[row.status] || row.status),
      h("span", { class: "num" }, (row.elapsed_ms / 1000).toFixed(1) + " с"),
      h("span", { class: "num" }, usd(row.cost_usd))),
    h("p", { class: "trace-info" }, [
      "#" + row.id, row.model, "Вызовов " + usage.llm_calls, "Из кеша " + usage.cached_calls,
      "Токенов на входе " + usage.prompt_tokens, "На выходе " + usage.completion_tokens,
      row.journey_id && "Поездка " + row.journey_id,
    ].filter(Boolean).join(" · ")), details);
  entry.addEventListener("toggle", async () => {
    if (!entry.open || details.dataset.loaded) return;
    details.dataset.loaded = "1";
    details.textContent = "Загружаю шаги…";
    try {
      const events = await api(`/api/admin/traces/${row.id}`);
      details.replaceChildren(events.length ? h("ol", {}, events.map(eventRow)) : "Нет отдельных этапов.");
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
