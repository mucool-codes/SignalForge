// Draws what the store holds, and sends clicks to the service.

import { BIN, BINS, MESSAGES, apply, createStore, minute, todaysIncidents, todaysWarnings, waitingReports } from "./store.js";

const DAY = 1440;
const RAMP = ["#1b2f47", "#1f4d80", "#2370cd", "#6aabf1", "#d3e7fd"]; // 0, 1+, 10+, 100+, 1,000+
const ALERT = "#f28a3c";
const TYPES = {
  processor_memory: "processor or memory fault",
  power: "power fault",
  network: "network fault",
  file_system: "file system failure",
  job_io: "job input/output failure",
  kernel_crash: "kernel crash",
  control_system: "control system failure",
  none: "no incident",
};
const LEVELS = { alarm: "Alarm", needs_a_look: "Needs a look", quiet: "Quiet" };
const OUTCOMES = { waiting: "waiting to see", incident: "an incident followed", nothing: "nothing followed" };

const $ = (id) => document.getElementById(id);
const store = createStore();
const ui = { summary: null, picked: null, rack: null, tip: null, dragging: false, error: "" };

const num = (n) => n.toLocaleString("en-US");
const plural = (n, word) => `${num(n)} ${word}${n === 1 ? "" : "s"}`;
const hhmm = (m) => [Math.floor(m / 60), Math.floor(m % 60)].map((x) => String(x).padStart(2, "0")).join(":");
const level = (n) => (n >= 1000 ? 4 : n >= 100 ? 3 : n >= 10 ? 2 : n >= 1 ? 1 : 0);
const sum = (list, from, to) => list.slice(from, to).reduce((a, b) => a + b, 0);
const typeName = (t) => TYPES[t] ?? t;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function paths(svg, list) {
  svg.replaceChildren(...list.map(({ d, fill }) => {
    const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("d", d);
    if (fill) p.setAttribute("fill", fill);
    return p;
  }));
}

/** Rebuild a part only when its data changed, so open details and keyboard focus survive. */
const drawn = {};
function changed(part, data) {
  const key = JSON.stringify(data);
  if (drawn[part] === key) return false;
  drawn[part] = key;
  return true;
}

// --- What is on screen

const clockMinute = () => Math.max(0, Math.min(DAY, minute(store, store.clock.now)));
const binsSoFar = () => Math.ceil(clockMinute() / BIN);
const rackBins = (name) => store.racks.get(name) ?? { lines: [], alerts: [] };
const pickedIncident = (today) => store.incidents.get(ui.picked) ?? today.at(-1);

function when(iso) {
  const m = minute(store, iso);
  return m >= 0 ? `at ${hhmm(m)}` : `on ${iso.slice(0, 10)} at ${iso.slice(11, 16)}`;
}

let frame = 0;
function redraw() {
  if (!frame) frame = requestAnimationFrame(() => { frame = 0; draw(); });
}

function draw() {
  if (!store.clock || !ui.summary) return;
  const today = todaysIncidents(store);
  const picked = pickedIncident(today);
  drawHeader(today);
  drawPins(today, picked);
  drawWarnings();
  drawTimeline();
  drawFloor();
  drawIncident(today, picked);
  drawChips();
}

function drawHeader(today) {
  const active = store.incidents.get(store.clock.active_incident);
  const last = today.at(-1);
  let text = "No incidents so far today.";
  if (active) {
    const n = today.indexOf(active) + 1;
    text = `Incident ${n} is active${active.racks.length ? ` on ${plural(active.racks.length, "rack")}` : ""}. It started ${when(active.start)}.`;
  } else if (last) text = `Quiet now. The last incident started ${when(last.start)}.`;
  if ($("headline").textContent !== text) $("headline").textContent = text;
  $("totals").textContent = `${plural(today.length, "incident")} and ${plural(sum(store.lines, 0, BINS), "log line")} so far today`;

  const waiting = waitingReports(store);
  $("waiting").hidden = !waiting.length;
  $("waiting").textContent = `${plural(waiting.length, "report")} waiting for your answer`;

  $("clock").textContent = hhmm(clockMinute());
  $("play").textContent = store.clock.playing ? "Pause" : "Play";
  if (document.activeElement !== $("day")) $("day").value = store.dayStart.slice(0, 10);
  $("speed").value = String(store.clock.speed);
  if (!ui.dragging) {
    $("time").value = clockMinute();
    $("time").setAttribute("aria-valuetext", hhmm(clockMinute()));
  }
}

function drawPins(today, picked) {
  if (!changed("pins", [store.dayStart, today.map((x) => x.id), picked?.id])) return;
  const focused = document.activeElement?.dataset?.incident;
  $("pins").replaceChildren(...today.map((x, i) => {
    const pin = el("button", {
      textContent: i + 1,
      title: `Incident ${i + 1}, started ${when(x.start)}`,
      // Picking the newest one goes back to following new incidents as they start.
      onclick: () => { ui.picked = x === todaysIncidents(store).at(-1) ? null : x.id; ui.error = ""; redraw(); },
    });
    pin.dataset.incident = x.id;
    pin.setAttribute("aria-label", pin.title);
    pin.setAttribute("aria-pressed", x === picked);
    pin.style.left = `${(100 * Math.max(0, minute(store, x.start))) / DAY}%`;
    return pin;
  }));
  if (focused) $("pins").querySelector(`[data-incident="${focused}"]`)?.focus();
}

function drawWarnings() {
  const warnings = todaysWarnings(store);
  if (!changed("warnings", [store.dayStart, warnings])) return;
  if (!warnings.length) {
    $("warnings").replaceChildren(el("span", { textContent: "None so far today." }));
    return;
  }
  $("warnings").replaceChildren(...warnings.map((w) => {
    const label = `Warning at ${hhmm(minute(store, w.t))}, ${OUTCOMES[w.outcome]}: ${w.message}`;
    const mark = el("i", { className: w.outcome, title: label });
    mark.setAttribute("role", "img");
    mark.setAttribute("aria-label", label);
    mark.style.left = `${(100 * minute(store, w.t)) / DAY}%`;
    return mark;
  }));
}

function bars(counts) {
  let d = "";
  counts.forEach((n, i) => {
    if (!n) return;
    const height = Math.max(3, Math.min(60, (60 * Math.log10(n + 1)) / 5));
    d += `M${i + 0.1} 60V${(60 - height).toFixed(1)}h.8V60z`;
  });
  return [{ d }];
}

function drawTimeline() {
  paths($("lines"), bars(store.lines));
  paths($("alerts"), bars(store.alerts));
  const cells = [...RAMP, ALERT].map((fill) => ({ fill, d: "" }));
  ui.summary.racks.forEach((name, y) => {
    const { lines, alerts } = rackBins(name);
    lines.forEach((n, x) => {
      if (n) cells[alerts[x] ? RAMP.length : level(n)].d += `M${x} ${y}h1v1h-1z`;
    });
  });
  paths($("cells"), cells);
  $("future").style.left = `${(100 * clockMinute()) / DAY}%`;
  drawTip();
}

function drawTip() {
  const tip = ui.tip;
  const show = tip && tip.bin < binsSoFar();
  $("tip").hidden = !show;
  if (!show) return;
  const name = ui.summary.racks[tip.row];
  const { lines, alerts } = rackBins(name);
  $("tip").textContent = `${name} at ${hhmm(tip.bin * BIN)}: ${plural(lines[tip.bin] ?? 0, "line")}, ${plural(alerts[tip.bin] ?? 0, "alert")}`;
  $("tip").style.left = `${Math.min(78, (100 * tip.bin) / BINS + 1)}%`;
  $("tip").style.top = `${Math.max(0, tip.row * 4 - 36)}px`;
}

function drawFloor() {
  const to = binsSoFar(), from = Math.max(0, to - 60 / BIN);
  ui.summary.racks.forEach((name, i) => {
    const row = rackBins(name), picked = ui.rack === name;
    const lines = sum(row.lines, from, to), alerts = sum(row.alerts, from, to), l = level(lines);
    const cell = $("floor").children[i];
    cell.title = `${name}: ${plural(lines, "line")}, ${plural(alerts, "alert")} in the last hour`;
    cell.setAttribute("aria-label", cell.title);
    cell.setAttribute("aria-pressed", picked);
    cell.style.background = RAMP[l];
    cell.style.color = l >= 3 ? "#10151b" : "#e8ecf1";
    cell.style.borderColor = picked ? "#fff" : alerts ? ALERT : "transparent";
    if (picked) $("rack-note").textContent = `${name} wrote ${plural(lines, "line")} in the last hour, ${num(alerts)} of them alerts. Today so far: ${num(sum(row.lines, 0, to))}.`;
  });
  if (ui.rack === null) $("rack-note").textContent = "Select a rack to see its numbers.";
}

function drawIncident(today, x) {
  const report = x && store.reports.get(x.id);
  const n = today.indexOf(x) + 1;
  if (changed("incident", [x && [x.id, x.start, x.first_chip, x.first_line], n, store.dayStart, report, ui.error])) {
    $("incident").replaceChildren(...(x ? incidentParts(x, n, report) : [
      el("h2", { textContent: "No incident yet" }),
      el("p", { className: "muted", textContent: "Press Play, or drag the time forward. Reports appear here when an incident starts." }),
    ]));
  }
  if (x) $("size").textContent = `${plural(x.alert_lines, "alert line")}${x.racks.length ? ` on ${plural(x.racks.length, "rack")}` : ", with no rack named"}`;
}

function incidentParts(x, n, report) {
  return [
    el("div", { className: "row" },
      el("h2", { textContent: `${n ? `Incident ${n}` : "Earlier incident"}, started ${when(x.start)}` }),
      el("span", { id: "size", className: "muted" })),
    el("p", { className: "raw" }, x.first_chip ?? "unknown chip", el("br"), x.first_line),
    ...reportParts(x, report),
  ];
}

function reportParts(x, r) {
  const note = (text) => [el("p", { className: "muted", textContent: text })];
  if (!r) return note("The agents start about 5 minutes after an incident begins.");
  if (r.status === "working") return note("The agents are working on this incident.");
  if (r.status === "failed") return note(`The agents could not finish their report. ${r.error ?? ""}`);
  return [
    el("p", { className: "verdict", textContent: r.verdict === "incident" ? `Agents say: ${typeName(r.type)}` : "Agents say: not an incident" }),
    el("p", { className: "summary", textContent: r.summary }),
    el("dl", {},
      el("dt", { textContent: "Level" }), el("dd", { textContent: LEVELS[r.level] ?? r.level }),
      el("dt", { textContent: "Confidence" }), el("dd", { textContent: `${r.confidence[0].toUpperCase()}${r.confidence.slice(1)}. ${r.confidence_why}` }),
      el("dt", { textContent: "Check first" }), el("dd", { textContent: r.next_step }),
      el("dt", { textContent: "Written by" }), el("dd", { textContent: r.source === "gemini" ? "Gemini" : "our fixed rules, without Gemini" })),
    el("h3", { textContent: "Claims and their evidence" }),
    ...r.claims.map((c) => claim(c, r.evidence)),
    decision(x, r),
  ];
}

function claim(c, evidence) {
  const found = evidence.filter((e) => c.evidence.includes(e.id));
  return el("details", {},
    el("summary", {}, el("span", { textContent: c.text }), el("span", { className: "mono muted", textContent: c.evidence.join(" ") })),
    ...found.map((e) => el("pre", { className: "raw", textContent: `${e.id} ${e.tool}\n${e.text}` })));
}

function decision(x, r) {
  if (r.decision) {
    const { approve, experts_type: truth } = r.decision;
    const said = r.verdict === "incident" ? r.type : "none";
    return el("p", { className: "decision" }, `You ${approve ? "approved" : "rejected"} this. The experts say: ${typeName(truth)}. ${said === truth ? "The agents said the same." : "The agents got it wrong."}`);
  }
  return el("div", { className: "decision" },
    el("button", { className: "primary", textContent: "Approve", onclick: (e) => decide(e, x.id, true) }),
    el("button", { className: "second", textContent: "Reject", onclick: (e) => decide(e, x.id, false) }),
    el("span", { className: "muted", role: "status", textContent: ui.error || "The experts' answer shows after you decide." }));
}

function drawChips() {
  if (!changed("chips", [store.chips, store.dayStart])) return;
  const from = Date.parse(ui.summary.first_day.slice(0, 10)), to = Date.parse(store.dayStart.slice(0, 10));
  const worst = [...store.chips].sort((a, b) => b.dates.length - a.dates.length).slice(0, 5);
  $("chips").replaceChildren(...(worst.length ? worst.map((c) => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 300 12");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", `Dates: ${c.dates.join(", ")}`);
    paths(svg, [{ d: c.dates.map((d) => `M${(296 * (Date.parse(d) - from)) / Math.max(1, to - from) + 1} 1h2v10h-2z`).join(""), fill: ALERT }]);
    return el("div", { className: "chip" }, el("div", { className: "row" }, el("span", { className: "mono", textContent: c.chip }), el("strong", { textContent: c.dates.length })), svg);
  }) : [el("p", { className: "muted", textContent: "None so far." })]));
}

function drawForecast() {
  const { incidents, warned, false_alarms_per_day: rate, period } = ui.summary.forecast;
  const square = (i) => `M${(i % 34) * 10} ${Math.floor(i / 34) * 10}h8v8h-8z`;
  const all = [...Array(incidents).keys()];
  $("forecast").setAttribute("viewBox", `0 0 340 ${Math.ceil(incidents / 34) * 10}`);
  $("forecast").setAttribute("aria-label", `${warned} of ${incidents} incidents had an early warning`);
  paths($("forecast"), [{ d: all.slice(warned).map(square).join(""), fill: "#36424f" }, { d: all.slice(0, warned).map(square).join(""), fill: "#84b9f3" }]);
  $("forecast-note").replaceChildren(el("strong", { textContent: `${warned} of ${incidents}` }), ` had an early warning, with ${rate} false alarms a day (${period}).`);
}

// --- Talking to the service

async function call(url, body) {
  const res = await fetch(url, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `the service answered ${res.status}`);
  return data;
}

function problem(text) {
  $("problem").hidden = !text;
  $("problem").textContent = text;
}

const replay = (change) => call("/api/replay", change).then(() => problem("")).catch((e) => problem(`The replay did not change: ${e.message}.`));

function jump(at) {
  ui.picked = null;
  return replay({ at });
}

const jumpTo = (minutes) => jump(`${store.dayStart.slice(0, 10)}T${hhmm(Math.min(DAY - 1, minutes))}:00`);

async function decide(event, incident, approve) {
  for (const b of event.target.parentElement.querySelectorAll("button")) b.disabled = true;
  // Stay on this incident, so the experts' answer is not swept away by a new one.
  ui.picked = incident;
  try {
    const { approve: saved, decided_at, experts_type } = await call("/api/decision", { incident, approve, note: "" });
    ui.error = "";
    const report = store.reports.get(incident);
    if (report) store.reports.set(incident, { ...report, decision: { approve: saved, decided_at, experts_type } });
  } catch (e) {
    ui.error = `Not saved: ${e.message}. Please try again.`;
    delete drawn.incident; // the same error twice must still enable the buttons again
  }
  redraw();
}

function listen() {
  const events = new EventSource("/api/stream");
  for (const type of MESSAGES) {
    events.addEventListener(type, (e) => { if (apply(store, type, JSON.parse(e.data))) redraw(); });
  }
  events.onopen = () => problem("");
  events.onerror = () => problem("Lost the connection to SignalForge. Trying again.");
}

// --- Start

function at(event) {
  const box = $("heat").getBoundingClientRect();
  const part = (v, size, n) => Math.max(0, Math.min(n - 1, Math.floor((v / size) * n)));
  return { bin: part(event.clientX - box.left, box.width, BINS), row: part(event.clientY - box.top, box.height, ui.summary.racks.length) };
}

function connectControls() {
  $("play").onclick = () => replay({ playing: !store.clock.playing });
  $("speed").onchange = (e) => replay({ speed: Number(e.target.value) });
  $("day").onchange = (e) => {
    if (e.target.value && e.target.validity.valid) jump(`${e.target.value}T00:00:00`);
  };
  $("time").oninput = (e) => {
    ui.dragging = true;
    $("clock").textContent = hhmm(Number(e.target.value));
  };
  $("time").onchange = (e) => { ui.dragging = false; jumpTo(Number(e.target.value)); };
  $("heat").onmousemove = (e) => { ui.tip = at(e); drawTip(); };
  $("heat").onmouseleave = () => { ui.tip = null; drawTip(); };
  $("heat").onclick = (e) => jumpTo((at(e).bin + 1) * BIN);
  $("waiting").onclick = () => { ui.picked = waitingReports(store)[0]?.incident ?? null; ui.error = ""; redraw(); };
}

function layout() {
  $("speed").append(...ui.summary.speeds.map((s) => el("option", { value: s, textContent: s === 1 ? "real time" : `${num(s)}x` })));
  $("day").min = ui.summary.first_day.slice(0, 10);
  $("day").max = ui.summary.last_day.slice(0, 10);
  $("rows").append(...[...Array(8).keys()].map((r) => el("span", { textContent: `R${r}0 to R${r}7` })));
  $("hours").append(...[0, 4, 8, 12, 16, 20, 24].map((h) => {
    const label = el("span", { textContent: hhmm(h * 60) });
    label.style.left = `${(100 * h) / 24}%`;
    return label;
  }));
  $("floor").append(...ui.summary.racks.map((name) =>
    el("button", { textContent: name.slice(1), onclick: () => { ui.rack = ui.rack === name ? null : name; redraw(); } })));
  const key = (text, style) => {
    const box = el("i");
    Object.assign(box.style, style);
    return el("span", {}, box, text);
  };
  $("legend").append(
    ...["0", "1+", "10+", "100+", "1,000+"].map((t, i) => key(t, { background: RAMP[i] })),
    key("has alerts", { borderColor: ALERT }));
}

try {
  ui.summary = await call("/api/summary");
  layout();
  drawForecast();
  connectControls();
  listen();
} catch (e) {
  $("headline").textContent = "SignalForge is not running";
  problem(`Could not reach the service: ${e.message}. Start it, then reload this page.`);
}
