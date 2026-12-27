// The Model health page: weekly drift, retraining and the offline HDFS results.

import { $, call, el, num, plural, problem } from "./dom.js";

const MODELS = {
  rule: "Simple rule",
  lightgbm_team: "LightGBM",
  logistic_regression: "Logistic regression",
  pca: "PCA, without labels",
  isolation_forest: "Isolation Forest, without labels",
  random_forest: "Random forest",
};
const modelName = (m) => MODELS[m] ?? m;
const day = (week) => week.slice(0, 10);
const months = new Intl.DateTimeFormat("en-GB", { month: "short", timeZone: "UTC" });
const month = (week) => months.format(new Date(`${day(week)}T00:00:00Z`));

/** One bar per week, a line at the oddest training week, and a mark where training ends. */
function weekChart(box, weeks, value, limit, show) {
  const top = 1.35 * Math.max(limit, ...weeks.map(value));
  const cut = weeks.findIndex((w) => w.period !== "train");
  const readout = el("p", { className: "readout muted", textContent: "Point at a bar to see its week." });
  const plot = el("div", { className: "plot" });
  weeks.forEach((w) => {
    const text = `Week of ${day(w.week)}: ${show(value(w))}`;
    const bar = el("i", { className: value(w) > limit ? "over" : "" });
    bar.style.height = `${(100 * value(w)) / top}%`;
    plot.append(el("div", { className: "week", title: text, onmouseenter: () => { readout.textContent = text; } }, bar));
  });
  plot.setAttribute("role", "img");
  plot.setAttribute("aria-label", `${weeks.filter((w) => value(w) > limit).length} of ${weeks.length} weeks are above the oddest training week, which had ${show(limit)}. The table below lists every week.`);
  const line = el("div", { className: "limit" }, el("span", { textContent: `oddest training week: ${show(limit)}` }));
  line.style.bottom = `${(100 * limit) / top}%`;
  plot.append(line);
  if (cut > 0) {
    const mark = el("div", { className: "cut" }, el("span", { textContent: "training ends" }));
    mark.style.left = `${(100 * cut) / weeks.length}%`;
    plot.append(mark);
  }
  const labels = el("div", { className: "months muted" }, ...weeks.map((w, i) =>
    el("span", { textContent: i === 0 || month(w.week) !== month(weeks[i - 1].week) ? month(w.week) : "" })));
  box.replaceChildren(plot, labels, readout);
}

function table(node, head, rows) {
  node.replaceChildren(
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { textContent: h, scope: "col" })))),
    el("tbody", {}, ...rows.map((cells) => el("tr", {}, ...cells.map((c) => el("td", {}, c))))),
  );
}

function drawWeeks({ weeks, kinds_limit: kinds, score_limit: score }) {
  const later = weeks.filter((w) => w.period !== "train");
  const reworded = later.filter((w) => w.messages_different), odd = later.filter((w) => w.numbers_different);
  $("headline").textContent = reworded.length
    ? `The log's messages changed: ${reworded.length} of the ${later.length} weeks after training have more new kinds of message than any training week.`
    : `The log still looks like the training months in all ${later.length} later weeks.`;
  weekChart($("kinds"), weeks, (w) => w.unseen_kinds, kinds, (n) => plural(n, "new kind"));
  weekChart($("score"), weeks, (w) => w.score, score, (n) => n.toFixed(2));
  $("weeks-note").textContent = reworded.length && !odd.length
    ? `Counts alone would have missed this: no later week was more unusual than the oddest training week, although the messages changed from ${day(reworded[0].week)}.`
    : `${plural(odd.length, "later week")} had counts more unusual than the oddest training week.`;
  table($("weeks-table"), ["Week from", "Log lines", "New kinds of message", "Lines with a new kind", "How unusual the counts were"],
    weeks.map((w) => [day(w.week), num(w.lines), w.unseen_kinds, `${(100 * w.unseen_share).toFixed(1)}%`, w.score.toFixed(2)]));
}

/** Lowest to highest run as a line, the middle run as a dot, luck as an upright mark. */
function range(low, middle, high, luck, max) {
  const at = (n) => `${(100 * n) / max}%`;
  const line = el("i", { className: "line" }), dot = el("i", { className: "dot" }), chance = el("i", { className: "luck" });
  line.style.left = at(low);
  line.style.width = at(high - low);
  dot.style.left = at(middle);
  chance.style.left = at(luck);
  const box = el("div", { className: "range" }, line, chance, dot);
  box.setAttribute("aria-hidden", "true"); // the numbers stand in the next cells
  return box;
}

function drawPlans({ incidents, rule, plans }) {
  const rows = [
    { model: "rule", plan: "never changes", runs: 1, caught_lowest: rule.caught, caught_median: rule.caught, caught_highest: rule.caught, ...rule },
    ...plans,
  ];
  const max = 1.05 * Math.max(...rows.flatMap((r) => [r.caught_highest, r.caught_by_luck]));
  $("plans-intro").textContent = `Incidents warned about in advance, of ${incidents} since October.`;
  table($("plans"), ["Model", "Version", "", "Caught", "By luck", "False alarms a day"], rows.map((r) => [
    modelName(r.model),
    r.plan,
    range(r.caught_lowest, r.caught_median, r.caught_highest, r.caught_by_luck, max),
    r.caught_lowest === r.caught_highest ? num(r.caught_median) : `${num(r.caught_median)} (${r.caught_lowest} to ${r.caught_highest} over ${r.runs} runs)`,
    r.caught_by_luck.toFixed(1),
    r.false_per_day.toFixed(2),
  ]));
  const best = plans.reduce((a, b) => (b.caught_median > a.caught_median ? b : a));
  const result = `${modelName(best.model)} (${best.plan}) is the best trained version with ${num(best.caught_median)}, and the rule catches ${num(rule.caught)}.`;
  $("plans-note").textContent = `${result} ${best.caught_median > rule.caught ? "Compare their false alarms before switching." : "So the rule stays the alarm."}`;
}

function drawHdfs(rows) {
  if (!rows?.length) return;
  $("hdfs-part").hidden = false;
  table($("hdfs"), ["Model", "F1 (1 is perfect)", "Precision", "Recall", "False alarms", "Missed failures"], rows.map((r) =>
    [modelName(r.model), r.f1.toFixed(3), r.precision.toFixed(3), r.recall.toFixed(3), num(r.false_alarms), num(r.missed)]));
}

try {
  const health = await call("/api/health");
  drawWeeks(health);
  drawPlans(health.retraining);
  drawHdfs(health.hdfs);
  $("content").hidden = false;
} catch (e) {
  $("headline").textContent = "No health numbers to show";
  problem(`Could not load them: ${e.message}.`);
}
