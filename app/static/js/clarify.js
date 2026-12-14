import { api } from "./api.js";
import { h } from "./ui.js";

function ask(dialog, step, canSkip) {
  return new Promise((resolve) => {
    const input = h("textarea", {
      class: "textarea", maxlength: 500, rows: 2, placeholder: "Свой ответ", "aria-label": "Ваш ответ",
    });
    const next = h("button", { class: "btn btn-primary", type: "submit", disabled: true }, "Ответить");
    input.addEventListener("input", () => { next.disabled = !input.value.trim(); });
    const options = step.choices.map((choice) =>
      h("button", { type: "button", class: "chip", onclick: () => resolve(choice) }, choice));
    const submit = (event) => {
      event.preventDefault();
      if (input.value.trim()) resolve(input.value.trim());
    };
    dialog.replaceChildren(
      h("form", { onsubmit: submit },
        h("span", { class: "eyebrow" }, "Уточнение " + step.number),
        h("h2", { id: "question" }, step.question),
        options.length > 0 && h("div", { class: "chips" }, options),
        input,
        h("div", { class: "dialog-actions" },
          h("button", { type: "button", class: "btn btn-ghost", onclick: () => resolve(null) }, "Назад"),
          canSkip && h("button", { type: "button", class: "btn", onclick: () => resolve("") }, "Сразу строить"),
          next,
        ),
      ),
    );
    (options[0] ?? input).focus();
  });
}

// Keep the form snapshot stable until planning begins. Closing the dialog cancels
// the submission, including while a decision is still on its way from the server.
export async function clarify(plan, needsCity) {
  const dialog = h("dialog", { class: "dialog interview", "aria-labelledby": "question" });
  document.body.append(dialog);
  const closed = new Promise((resolve) => dialog.onclose = () => resolve(null));
  dialog.showModal();
  try {
    let payload = plan;
    while (true) {
      dialog.replaceChildren(
        h("p", { id: "question", role: "status" }, "Проверяю, всё ли понятно для маршрута…"),
        h("button", { type: "button", class: "btn btn-ghost", onclick: () => dialog.close() }, "Назад"),
      );
      const request = api("/api/clarify", { method: "POST", body: payload });
      const step = await Promise.race([request, closed]);
      if (!dialog.open || !step) return null;
      if (!step.question) return step.clarifications;
      const answer = await Promise.race([ask(dialog, step, !needsCity || step.number > 1), closed]);
      if (answer === null) return null;
      payload = { handle: step.handle, answer };
    }
  } finally {
    dialog.close();
    dialog.remove();
  }
}
