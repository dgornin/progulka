import { api } from "./api.js";
import { confirmDialog, h, toast } from "./ui.js";

const hint = (text) => h("p", { class: "field-hint" }, text);
const row = (...items) => h("div", { class: "group-actions" }, ...items);
const groupUrl = (id) => `/api/groups/${encodeURIComponent(id)}`;

function button(label, action, style = "") {
  const el = h("button", { class: "btn btn-sm " + style, type: "button" }, label);
  el.addEventListener("click", async () => {
    el.disabled = true;
    try {
      await action();
    } catch (error) {
      toast(error.message, "error");
    } finally {
      el.disabled = false;
    }
  });
  return el;
}

// Only the small roster is polled. Reload the map after an actual route change,
// keeping the current day and any wish still being typed.
export function planningGroup(user, { replan, refreshRoute, busy }) {
  const panel = document.getElementById("group-panel");
  const count = document.getElementById("group-count");
  const body = document.getElementById("group-body");
  const roster = h("ul", { class: "group-roster", "aria-live": "polite" });
  const guide = hint("");
  const actions = h("div", { class: "group-tools" });
  let group = null;
  let journeyId = null;
  let version = null;
  let link = "";
  let serial = 0;

  function reset(journey) {
    serial++;
    group = null;
    link = "";
    journeyId = journey;
    panel.hidden = user.is_demo;
    panel.open = false;
    count.hidden = true;
    const title = h("input", { class: "input", maxlength: 100, placeholder: "Казань в мае", "aria-label": "Название поездки" });
    body.replaceChildren(
      hint("Пригласите до шести попутчиков. Они увидят маршрут с точкой старта и смогут добавить пожелания. Изменять маршрут можете только вы."),
      ...(journey ? [] : [h("label", { class: "field" }, "Название для группы", title)]),
      button("Создать группу", async () => {
        const { id } = await api("/api/groups", { method: "POST", body: { title: title.value, journey_id: journey } });
        if (!journey) history.replaceState(null, "", `/app/new?group=${id}`);
        await connect(id, journey);
      }, "btn-primary"),
    );
  }

  async function connect(id, journey, updated) {
    reset(journey);
    if (!id || user.is_demo) return;
    panel.hidden = true;
    const request = ++serial;
    const data = await api(groupUrl(id));
    if (request !== serial) return;
    group = data;
    version = updated;
    if (group.journey_id !== journey) {
      location.replace(group.journey_id ? `/app/trips/${encodeURIComponent(group.journey_id)}` : "/app/trips");
      return;
    }
    const mine = group.members.find((member) => member.user_id === user.id);
    panel.open = true;
    panel.hidden = false;
    body.replaceChildren(
      h("div", {}, h("h2", {}, group.title), hint("Организатор · " + group.organizer)),
      roster,
      mine ? wishEditor(mine) : guide,
      actions,
      row(button("Обновить", refresh, "btn-ghost"),
        button(mine ? "Выйти из группы" : "Закрыть группу", () => close(mine), "btn-ghost")),
    );
    render();
    return group;
  }

  function wishEditor(mine) {
    const input = h("textarea", { class: "textarea", rows: 3, maxlength: 150, placeholder: "Хочу в парк и на рынок. Не больше 5 км пешком." }, mine.wish);
    const save = button("Сохранить пожелание", async () => {
      await api(groupUrl(group.id) + "/wish", { method: "PUT", body: { wish: input.value } });
      await refresh();
      toast(input.value.trim() ? "Пожелание сохранено" : "Пожелание удалено", "ok");
    }, "btn-primary");
    return h("div", { class: "group-tools" },
      h("label", { class: "field" }, "Ваше пожелание", input),
      hint("Пожелание видят все участники. Чтобы его убрать, сохраните пустое поле."),
      save,
    );
  }

  async function close(mine) {
    const confirmed = await confirmDialog({
      title: mine ? "Выйти из группы?" : "Закрыть группу?",
      text: mine ? "Ваше пожелание исчезнет, а доступ к маршруту закроется."
        : "Все попутчики потеряют доступ. Готовый маршрут останется у вас.",
      confirmLabel: mine ? "Выйти" : "Закрыть группу",
    });
    if (!confirmed) return;
    await api(groupUrl(group.id) + (mine ? "/members/" + user.id : ""), { method: "DELETE" });
    if (mine) location.replace("/app/trips");
    else {
      if (!journeyId) history.replaceState(null, "", "/app/new");
      reset(journeyId);
    }
  }

  async function invite() {
    const { token } = await api(groupUrl(group.id) + "/invite", { method: "POST" });
    await refresh();
    if (group?.invite_until) {
      link = new URL(`/app/trips#join=${token}`, location.origin).href;
      render();
    }
  }

  function render() {
    count.hidden = false;
    count.textContent = group.members.length + 1;
    roster.replaceChildren(...group.members.map((member) => h("li", {},
      h("div", {}, h("strong", {}, member.name, member.user_id === user.id && " · вы"),
        member.wish ? h("p", {}, member.wish) : hint("Пока без пожеланий")),
      group.is_owner && button("Исключить", async () => {
        if (!await confirmDialog({ title: "Исключить из группы?", text: member.name, confirmLabel: "Исключить" })) return;
        await api(groupUrl(group.id) + "/members/" + member.user_id, { method: "DELETE" });
        await refresh();
      }, "btn-ghost"),
    )));
    if (!group.is_owner) {
      actions.replaceChildren(hint(journeyId ? "Маршрут обновится после правок организатора." : "Когда организатор построит маршрут, он появится здесь."));
      return;
    }
    guide.textContent = journeyId
      ? "Когда пожелания изменятся, вы сможете перестроить маршрут для всех."
      : "Заполните форму ниже. Агент учтёт пожелания при построении маршрута. Группа сохранится в «Моих путешествиях».";
    const wishes = group.members.map((m) => m.wish).filter(Boolean);
    const field = h("input", { class: "input", readonly: true, value: link, "aria-label": "Ссылка для попутчика", onclick: (e) => e.target.select() });
    const copy = button("Скопировать", async () => {
      try {
        await navigator.clipboard.writeText(field.value);
        toast("Ссылка скопирована", "ok");
      } catch {
        field.select();
        toast("Скопируйте выделенную ссылку");
      }
    });
    actions.replaceChildren(...[
      journeyId && wishes.length > 0 && button("Учесть пожелания в маршруте", async () => {
        if (busy()) return;
        if (await confirmDialog({ title: "Перестроить маршрут?", text: "Агент учтёт пожелания всей группы. Новый маршрут увидят все попутчики.", confirmLabel: "Перестроить", danger: false })) {
          await replan(group.id, wishes);
        }
      }, "btn-primary"),
      group.members.length < 6 && hint("Ссылка для одного человека действует 48 часов. Новая ссылка отменяет предыдущую."),
      link && field,
      row(link && copy,
        group.members.length < 6 && button(group.invite_until ? "Новая ссылка" : "Создать ссылку", invite),
        group.invite_until && button("Отозвать", async () => {
          await api(groupUrl(group.id) + "/invite", { method: "DELETE" });
          await refresh();
        }, "btn-ghost")),
    ].filter(Boolean));
  }

  async function refresh() {
    if (!group || busy()) return;
    const request = ++serial;
    const data = await api(groupUrl(group.id));
    if (request !== serial || busy()) return;
    if (data.is_owner !== group.is_owner) return location.replace("/app/trips");
    if (data.is_owner && data.journey_id && !journeyId) {
      location.replace(`/app/trips/${encodeURIComponent(data.journey_id)}`);
      return;
    }
    if (!data.is_owner && data.journey_id && data.updated_at !== version) {
      version = await refreshRoute(data.journey_id);
      journeyId = data.journey_id;
    }
    if (JSON.stringify(data) === JSON.stringify(group)) return;
    if (data.invite_until !== group.invite_until && group.invite_until) link = "";
    if (!data.invite_until) link = "";
    group = data;
    render();
  }

  const poll = async () => {
    if (document.hidden || !group) return;
    try {
      await refresh();
    } catch (error) {
      if ([401, 403, 404].includes(error.status)) location.replace("/app/trips");
    }
  };
  setInterval(poll, 12000);
  document.addEventListener("visibilitychange", poll);

  function published(id) {
    if (!group || journeyId) return reset(id);
    journeyId = id;
    render();
  }

  return { connect, reset, published, draft: () => group && !journeyId && group.is_owner ? group.id : null };
}
