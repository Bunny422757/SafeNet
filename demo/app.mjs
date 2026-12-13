import { correct, emptyFilters, findComments, incoming, initial, newState, paginate, statuses, sync } from "./state.mjs";

const byId = (id) => document.getElementById(id);
const element = (tag, text, className) => {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
};
const button = (label, action, style = "quiet") => {
  const item = element("button", label, style);
  item.type = "button";
  item.addEventListener("click", action);
  return item;
};
const options = (select, values) => values.forEach(value => select.add(new Option(value, value)));
const dialog = byId("correction");
const form = dialog.querySelector("form");
let state = newState();
let status = "review";
let page = 1;
let selectedId = 1;
let correctedId;
let activeView;
let filters = { ...emptyFilters };

options(byId("language"), [...new Set([...initial, ...incoming].map(item => item.language))]);
options(byId("category"), [...new Set([...initial, ...incoming].map(item => item.category).concat("Harassment", "Other"))]);
Object.entries(statuses).filter(([key]) => key !== "review").forEach(([key, label]) => {
  form.elements.status.add(new Option(label, key));
});
options(form.elements.category, ["Personal criticism", "Harassment", "Other"]);

function announce(message) {
  byId("announcement").textContent = message;
}

function renderStats() {
  const total = state.comments.length;
  const values = [["sample comments", total], ...Object.entries(statuses).map(([key, label]) =>
    [label.toLowerCase(), state.comments.filter(item => item.status === key).length])];
  byId("stats").replaceChildren(...values.map(([label, count]) => {
    const item = element("div");
    item.append(element("dt", label), element("dd", String(count)));
    return item;
  }));
  byId("sync").disabled = state.synced;
  byId("sync").textContent = state.synced ? "Sample sync complete" : "Simulate sync";
}

function review(item) {
  const pane = byId("selection");
  if (!item) {
    pane.replaceChildren(element("p", "Select a comment to see its review history.", "meta"));
    return;
  }
  const evidence = element("div", undefined, "evidence");
  evidence.append(element("span", `Preset · ${statuses[item.predicted]}`, "tag"), element("span", item.category, "tag"));
  if (item.disagreement) evidence.append(element("span", "Models disagree", "tag warn"));
  if (item.correction) evidence.append(element("span", `Human label · ${item.correction.category}`, "tag"));
  const scores = element("dl", undefined, "scores");
  for (const [label, score] of [["BERT", item.bert], ["SafeNet", item.adapted]]) {
    const value = element("div");
    value.append(element("dt", label), element("dd", `${score}%`));
    scores.append(value);
  }
  const text = element("blockquote", item.text);
  text.dir = "auto";
  const actions = element("div", undefined, "actions");
  actions.append(button("Record correction", () => openCorrection(item), "primary"));
  pane.replaceChildren(
    text, element("p", `${item.author} · ${item.language}`, "meta"), evidence, scores, actions,
    element("p", item.language === "Telugu script"
      ? "Native Telugu requires human review. Automatic removal is unavailable."
      : "Preset scores are illustrative. Automatic removal is unavailable.", "safety"),
  );
}

function render(focusSelector) {
  const matching = findComments(state.comments, status, filters);
  const result = paginate(matching, page);
  page = result.current;
  if (!result.items.some(item => item.id === selectedId)) selectedId = result.items[0]?.id;
  renderStats();
  byId("tabs").replaceChildren(...Object.entries(statuses).map(([key, label]) => {
    const count = state.comments.filter(item => item.status === key).length;
    const tab = button(`${label} (${count})`, () => {
      status = key;
      page = 1;
      render(`[data-status="${key}"]`);
    }, "");
    tab.dataset.status = key;
    tab.setAttribute("aria-pressed", String(key === status));
    return tab;
  }));
  const rows = result.items.map(item => {
    const row = element("li");
    const trigger = button("", () => {
      selectedId = item.id;
      render(`[data-comment="${item.id}"]`);
      if (matchMedia("(max-width: 670px)").matches) byId("review-heading").focus();
    }, "comment");
    trigger.dataset.comment = String(item.id);
    trigger.setAttribute("aria-pressed", String(item.id === selectedId));
    trigger.setAttribute("aria-controls", "selection");
    const meta = element("span", undefined, "meta");
    meta.append(element("strong", item.author), element("span", item.language));
    const excerpt = element("span", item.text, "excerpt");
    excerpt.dir = "auto";
    trigger.append(meta, excerpt);
    row.append(trigger);
    return row;
  });
  byId("comments").replaceChildren(...rows);
  byId("results").textContent = matching.length ? `${matching.length} matching comments` : "No comments match these filters.";
  byId("page").textContent = `Page ${page} of ${result.total}`;
  byId("previous").disabled = page <= 1;
  byId("next").disabled = page >= result.total;
  review(result.items.find(item => item.id === selectedId));
  byId("activity").replaceChildren(...state.activity.slice(0, 4).map(message => element("li", message)));
  if (focusSelector) document.querySelector(focusSelector)?.focus();
}

function clearFilters() {
  filters = { ...emptyFilters };
  byId("search").value = "";
  byId("language").value = "";
  byId("category").value = "";
  byId("disagreement").checked = false;
  page = 1;
}

function syncCategoryRequirement() {
  const neutral = form.elements.status.value === "neutral";
  form.elements.category.disabled = neutral;
  form.elements.category.required = !neutral;
}

function openCorrection(item) {
  correctedId = item.id;
  form.reset();
  form.elements.status.value = item.correction?.status ?? (item.status === "toxic" ? "toxic" : "neutral");
  const knownCategories = Array.from(form.elements.category.options, option => option.value);
  const category = item.correction?.category ?? item.category;
  form.elements.category.value = knownCategories.includes(category) ? category : "Other";
  syncCategoryRequirement();
  byId("correction-error").hidden = true;
  dialog.showModal();
}

form.elements.status.addEventListener("change", syncCategoryRequirement);
byId("cancel").addEventListener("click", () => dialog.close());
form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!correct(state, correctedId, form.elements.status.value, form.elements.category.value)) {
    byId("correction-error").textContent = "Choose a classification and a category.";
    byId("correction-error").hidden = false;
    return;
  }
  const item = state.comments.find(comment => comment.id === correctedId);
  dialog.close();
  render(`[data-comment="${item.id}"]`);
  if (!document.querySelector(`[data-comment="${item.id}"]`)) {
    byId("tabs").querySelector("[aria-pressed=true]").focus();
  }
  announce(`Correction saved. The comment is in the ${statuses[item.status]} queue.`);
});

for (const [id, name] of [["search", "text"], ["language", "language"], ["category", "category"], ["disagreement", "disagreement"]]) {
  byId(id).addEventListener(id === "search" ? "input" : "change", (event) => {
    filters[name] = id === "disagreement" ? event.target.checked : event.target.value;
    page = 1;
    render();
  });
}
byId("filter-toggle").addEventListener("click", (event) => {
  const shown = byId("filters").hidden;
  byId("filters").hidden = !shown;
  event.currentTarget.setAttribute("aria-expanded", String(shown));
});
byId("clear-filters").addEventListener("click", () => { clearFilters(); render(); });
byId("previous").addEventListener("click", () => { page -= 1; render(); });
byId("next").addEventListener("click", () => { page += 1; render(); });
byId("sync").addEventListener("click", () => { const count = sync(state); render(); announce(`${count} sample comments added.`); });
byId("reset").addEventListener("click", () => {
  state = newState();
  status = "review";
  selectedId = 1;
  clearFilters();
  render();
  announce("Demo reset.");
});

function route() {
  const view = location.hash === "#models" ? "models" : "queue";
  byId("models").hidden = view !== "models";
  byId("queue").hidden = view !== "queue";
  document.querySelectorAll("[data-view]").forEach(link => {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (activeView && activeView !== view) byId(`${view}-heading`).focus();
  activeView = view;
}
window.addEventListener("hashchange", route);

const percent = value => `${(value * 100).toFixed(1)}%`;
function renderBenchmarks(report) {
  const root = byId("benchmark");
  const summary = element("p", `${report.englishSamples} held-out English comments · ${report.teluguSamples} native Telugu hate-speech examples · ${report.contrastiveSamples} contrastive examples`);
  const scroll = element("div", undefined, "table-wrap");
  const table = element("table");
  const header = table.createTHead().insertRow();
  for (const label of ["Model", "Accuracy", "Macro F1", "Toxic recall"]) {
    const cell = element("th", label);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  for (const model of report.models) {
    const row = body.insertRow();
    row.append(element("th", model.name));
    row.firstChild.scope = "row";
    for (const score of [percent(model.accuracy), model.macroF1.toFixed(3), percent(model.recall)]) row.append(element("td", score));
  }
  scroll.append(table);
  const info = element("details");
  info.append(element("summary", "Moderation policy and inference timing"));
  info.append(element("p", `Direct decision accuracy: ${percent(report.directAccuracy)}. Sent to review: ${percent(report.reviewRate)}. Automatic eligibility: ${report.automaticCount} comments.`));
  info.append(element("p", `CPU batch median: ${report.cpuBaseline.toFixed(2)} s before and ${report.cpuOptimized.toFixed(2)} s after optimization.`));
  root.replaceChildren(summary, scroll, info, element("p", "These are offline benchmark results. Production accuracy is unmeasured.", "meta"));
}

render();
route();
try {
  const response = await fetch(new URL("./benchmark.json", import.meta.url));
  if (!response.ok) throw new Error("Benchmark response failed.");
  renderBenchmarks(await response.json());
} catch {
  byId("benchmark").textContent = "Benchmark results are unavailable. Open the demo through a local web server.";
}
