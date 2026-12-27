// Keeps what the service has sent. No drawing and no network here, so it can be tested alone.
// The message format is described in the service contract; every message overwrites older values.

export const BIN = 10; // minutes per column on the timeline
export const BINS = (24 * 60) / BIN;

const ms = (iso) => Date.parse(`${iso}Z`); // log times have no zone; treat them all alike
const byId = (list, key) => new Map(list.map((x) => [x[key], x]));

export function createStore() {
  return { run: null, dayStart: null, clock: null, racks: new Map(), lines: [], alerts: [], incidents: new Map(), warnings: new Map(), reports: new Map(), chips: [] };
}

/** Minutes since midnight of the day on screen. Negative for the day before. */
export const minute = (store, iso) => (ms(iso) - ms(store.dayStart)) / 60000;

function clearBins(store, dayStart) {
  store.dayStart = dayStart;
  store.racks = new Map();
  store.lines = Array(BINS).fill(0);
  store.alerts = Array(BINS).fill(0);
}

function setBins(store, bins) {
  for (const { t, rack, lines, alerts } of bins) {
    const i = Math.floor(minute(store, t) / BIN);
    if (i < 0 || i >= BINS) continue;
    if (!store.racks.has(rack)) store.racks.set(rack, { lines: Array(BINS).fill(0), alerts: Array(BINS).fill(0) });
    const row = store.racks.get(rack);
    // Values are totals so far, so only the change is added to the machine's total.
    store.lines[i] += lines - row.lines[i];
    store.alerts[i] += alerts - row.alerts[i];
    row.lines[i] = lines;
    row.alerts[i] = alerts;
  }
}

/** Apply one message. Returns false if it belongs to a replay that was left by a jump. */
export function apply(store, type, data) {
  if (type === "snapshot") {
    clearBins(store, data.day_start);
    setBins(store, data.bins);
    Object.assign(store, {
      run: data.run,
      clock: data.clock,
      incidents: byId(data.incidents, "id"),
      warnings: byId(data.warnings, "id"),
      reports: byId(data.reports, "incident"),
      chips: data.repeat_chips,
    });
    return true;
  }
  if (data.run !== store.run) return false;
  if (type === "clock") store.clock = data;
  else if (type === "day") clearBins(store, data.day_start);
  else if (type === "bins") setBins(store, data.bins);
  else if (type === "incident") store.incidents.set(data.id, data);
  else if (type === "warning") store.warnings.set(data.id, data);
  else if (type === "report") store.reports.set(data.incident, data);
  else if (type === "repeat_chips") store.chips = data.chips;
  return true;
}

export const MESSAGES = ["snapshot", "clock", "day", "bins", "incident", "warning", "report", "repeat_chips"];

/** Incidents with an alert on the day on screen, oldest first. Older ones stay in the store. */
export const todaysIncidents = (store) =>
  [...store.incidents.values()].filter((x) => x.active || minute(store, x.last_alert) >= 0).sort((a, b) => ms(a.start) - ms(b.start));

export const todaysWarnings = (store) => [...store.warnings.values()].filter((w) => minute(store, w.t) >= 0);

/** Finished reports nobody has answered yet, oldest first. */
export const waitingReports = (store) =>
  [...store.reports.values()].filter((r) => r.status === "ready" && !r.decision && store.incidents.has(r.incident)).sort((a, b) => a.incident - b.incident);
