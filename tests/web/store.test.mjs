// Run with: node --test tests/web/
import assert from "node:assert/strict";
import { test } from "node:test";

import { apply, createStore, todaysIncidents, waitingReports } from "../../src/signalforge/serve/web/store.js";

const incident = (id, start, last_alert, active = false) => ({ run: 1, id, start, last_alert, active, alert_lines: 1, racks: ["R00"] });
const snapshot = (extra = {}) => ({
  run: 1, day_start: "2005-11-21T00:00:00", clock: { run: 1, now: "2005-11-21T10:25:00" },
  bins: [], incidents: [], warnings: [], reports: [], repeat_chips: [], ...extra,
});
const bin = (t, rack, lines, alerts = 0) => ({ t: `2005-11-21T${t}:00`, rack, lines, alerts });

function open(extra) {
  const store = createStore();
  apply(store, "snapshot", snapshot(extra));
  return store;
}

test("bins overwrite, they do not add", () => {
  const store = open({ bins: [bin("10:20", "R30", 120, 4)] });
  apply(store, "bins", { run: 1, bins: [bin("10:20", "R30", 150, 6)] });
  assert.equal(store.racks.get("R30").lines[62], 150);
  assert.equal(store.lines[62], 150);
  assert.equal(store.alerts[62], 6);
});

test("lines without a rack count towards the machine total only", () => {
  const store = open({ bins: [bin("00:00", "R00", 5), bin("00:00", null, 2)] });
  assert.equal(store.lines[0], 7);
  assert.equal(store.racks.get("R00").lines[0], 5);
});

test("messages from before a jump are ignored", () => {
  const store = open();
  apply(store, "snapshot", snapshot({ run: 2 }));
  assert.equal(apply(store, "bins", { run: 1, bins: [bin("10:20", "R30", 9)] }), false);
  assert.equal(store.lines[62], 0);
});

test("a snapshot replaces everything, so jumping back removes later incidents", () => {
  const store = open({ incidents: [incident(1, "2005-11-21T09:00:00", "2005-11-21T09:05:00")] });
  apply(store, "snapshot", snapshot({ run: 2 }));
  assert.equal(store.incidents.size, 0);
});

test("midnight clears the day but keeps reports that still need an answer", () => {
  const store = open({
    bins: [bin("10:20", "R30", 9)],
    incidents: [incident(1, "2005-11-21T09:00:00", "2005-11-21T09:05:00"), incident(2, "2005-11-21T23:50:00", "2005-11-21T23:55:00", true)],
    reports: [{ incident: 1, status: "ready", decision: null }, { incident: 2, status: "working", decision: null }],
  });
  apply(store, "day", { run: 1, day_start: "2005-11-22T00:00:00" });
  assert.equal(store.lines[62], 0);
  assert.deepEqual(todaysIncidents(store).map((x) => x.id), [2]); // still active
  assert.deepEqual(waitingReports(store).map((r) => r.incident), [1]);
});
