"""The streaming version of our offline rules.

The offline code sees the whole log at once. This engine is handed log lines in time order,
a slice at a time, and must reach the same answers while knowing only the past: incidents
(alerts less than 30 minutes apart), early warnings (the Phase 2 rule, checked every 5
minutes), line counts per rack, and chips that keep failing.

The engine never sees the experts' label names. It does see which lines are alerts, as the
offline episodes do.
"""

import copy
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import polars as pl

STEP = timedelta(minutes=5)  # the rule looks at the log this often, as offline
BIN = "10m"
CHIP = re.compile(r"R..-M.-N.*:J")
DAY = timedelta(days=1)


@dataclass
class Incident:
    id: int
    start: datetime
    last_alert: datetime
    first_chip: str | None
    first_line: str
    alert_lines: int = 0
    racks: set[str] = field(default_factory=set)
    first_chips: set[str] = field(default_factory=set)  # with an alert in the first minutes
    active: bool = True

    def view(self) -> dict:
        return {
            "id": self.id,
            "start": self.start,
            "last_alert": self.last_alert,
            "active": self.active,
            "alert_lines": self.alert_lines,
            "racks": sorted(self.racks),
            "first_chip": self.first_chip,
            "first_line": self.first_line,
        }


@dataclass
class Warn:
    id: int
    t: datetime
    template_id: int
    message: str
    outcome: str = "waiting"  # waiting, incident, nothing
    incident: int | None = None

    def view(self) -> dict:
        return dict(self.__dict__)


def midnight(t: datetime) -> datetime:
    return t.replace(hour=0, minute=0, second=0, microsecond=0)


class Engine:
    def __init__(
        self,
        start: datetime,
        rule_templates: list[int],
        gap: int = 30,
        lookback: int = 60,
        min_lead: int = 5,
        horizon: int = 60,
        first_minutes: int = 10,
    ):
        self.now = midnight(start)
        self.rule_templates = rule_templates
        self.gap, self.lookback = timedelta(minutes=gap), timedelta(minutes=lookback)
        self.min_lead, self.horizon = timedelta(minutes=min_lead), timedelta(minutes=horizon)
        self.first_minutes = timedelta(minutes=first_minutes)
        self.last_alert: datetime | None = None
        self.silent_until = self.now
        self.rule_lines: deque[tuple[datetime, int, str]] = deque()  # the last hour of them
        self.incidents: list[Incident] = []  # today's, and one still active from before
        self.warnings: list[Warn] = []
        self.incident_count = 0
        self.warning_count = 0
        self.bins: dict[tuple[datetime, str | None], list[int]] = {}
        self.failures: dict[str, list[str]] = {}  # chip -> dates of its single-chip incidents

    def copy(self) -> "Engine":
        return copy.deepcopy(self)

    # --- feeding
    def advance(self, lines: pl.DataFrame, to: datetime) -> list[tuple[str, dict]]:
        """Take the lines in [now, to) and return what changed, as (event name, data)."""
        if to < self.now:
            raise ValueError("the clock cannot run backwards; start from an earlier checkpoint")
        if len(lines) and (lines["t"].min() < self.now or lines["t"].max() >= to):
            raise ValueError("lines outside the slice: the engine may not see the future")
        events: list[tuple[str, dict]] = []
        while self.now < to:
            end = min(to, midnight(self.now) + DAY)
            part = lines.filter((pl.col("t") >= self.now) & (pl.col("t") < end))
            events += self._advance_in_day(part, end)
            if end == midnight(end):
                events += self._new_day(end)
        return events

    def _advance_in_day(self, lines: pl.DataFrame, to: datetime) -> list[tuple[str, dict]]:
        out = self._count(lines) if len(lines) else []
        changed: dict[int, Incident] = {}
        warned: dict[int, Warn] = {}
        alerts, rule = self._by_step(lines)
        while self.now < to:
            step_start = self.now - (self.now - datetime.min) % STEP
            end = min(to, step_start + STEP)
            for t, tpl, message in rule.get(step_start, []):
                self.rule_lines.append((t, tpl, message))
            if step_start in alerts:
                self._alerts(alerts[step_start], changed, warned)
            self.now = end
            if end == step_start + STEP:
                self._check(changed, warned)
        out += [("warning", w.view()) for w in warned.values()]
        return out + [("incident", i.view()) for i in changed.values()]

    def _by_step(self, lines: pl.DataFrame) -> tuple[dict, dict]:
        """Alert lines per step and node, and the rule's lines per step."""
        step = pl.col("t").dt.truncate("5m").alias("step")
        alerts: dict[datetime, list[dict]] = {}
        rule: dict[datetime, list[tuple]] = {}
        if lines.is_empty():
            return alerts, rule
        rows = (
            lines.filter("is_alert")
            .group_by(step, "node", maintain_order=True)
            .agg(
                pl.col("rack").first(),
                pl.col("t").first().alias("first"),
                pl.col("t").last().alias("last"),
                pl.col("message").first(),
                pl.len().alias("n"),
            )
        )
        for r in rows.iter_rows(named=True):
            alerts.setdefault(r["step"], []).append(r)
        hits = lines.filter(~pl.col("is_alert"), pl.col("template_id").is_in(self.rule_templates))
        for s, *r in hits.select(step, "t", "template_id", "message").iter_rows():
            rule.setdefault(s, []).append(tuple(r))
        return alerts, rule

    def _alerts(self, rows: list[dict], changed: dict, warned: dict) -> None:
        first = rows[0]  # rows keep the order of the log
        if self.last_alert is None or first["first"] - self.last_alert > self.gap:
            self.incident_count += 1
            new = Incident(
                self.incident_count, first["first"], first["first"], first["node"], first["message"]
            )
            self.incidents.append(new)
            for w in self.warnings:
                if w.outcome == "waiting" and self.min_lead <= new.start - w.t < self.horizon:
                    w.outcome, w.incident = "incident", new.id
                    warned[w.id] = w
        inc = self.incidents[-1]
        for r in rows:
            inc.alert_lines += r["n"]
            inc.last_alert = max(inc.last_alert, r["last"])
            if r["rack"]:
                inc.racks.add(r["rack"])
            if r["first"] <= inc.start + self.first_minutes and CHIP.match(r["node"] or ""):
                inc.first_chips.add(r["node"])
        self.last_alert = inc.last_alert
        changed[inc.id] = inc

    def _check(self, changed: dict, warned: dict) -> None:
        """At every 5-minute step: close quiet incidents, settle warnings, try the rule."""
        now = self.now
        quiet = self.last_alert is None or now - self.last_alert > self.gap
        if quiet and self.incidents and self.incidents[-1].active:
            inc = self.incidents[-1]
            inc.active = False
            changed[inc.id] = inc
            if len(inc.first_chips) == 1:
                chip = next(iter(inc.first_chips))
                self.failures.setdefault(chip, []).append(f"{inc.start:%Y-%m-%d}")
        for w in self.warnings:
            if w.outcome == "waiting" and now - w.t >= self.horizon:
                w.outcome = "nothing"
                warned[w.id] = w
        while self.rule_lines and self.rule_lines[0][0] < now - self.lookback:
            self.rule_lines.popleft()
        if quiet and self.rule_lines and now >= self.silent_until:
            _, tpl, message = self.rule_lines[-1]
            self.warning_count += 1
            w = Warn(self.warning_count, now, tpl, message)
            self.warnings.append(w)
            self.silent_until = now + self.horizon
            warned[w.id] = w

    def _count(self, lines: pl.DataFrame) -> list[tuple[str, dict]]:
        n = lines.group_by(pl.col("t").dt.truncate(BIN).alias("bin"), "rack").agg(
            pl.len(), pl.col("is_alert").sum()
        )
        keys = []
        for t, rack, total, alerts in n.sort("bin", "rack").iter_rows():
            c = self.bins.setdefault((t, rack), [0, 0])
            c[0] += total
            c[1] += alerts
            keys.append((t, rack))
        return [("bins", {"bins": self._bins(keys)})]

    def _bins(self, keys) -> list[dict]:
        return [
            {"t": t, "rack": r, "lines": self.bins[t, r][0], "alerts": self.bins[t, r][1]}
            for t, r in keys
        ]

    def _new_day(self, day: datetime) -> list[tuple[str, dict]]:
        self.bins = {}
        self.incidents = [i for i in self.incidents if i.active]
        self.warnings = [w for w in self.warnings if w.outcome == "waiting"]
        return [("day", {"day_start": day}), ("repeat_chips", self.repeat_chips())]

    # --- reading
    def repeat_chips(self) -> dict:
        chips = [{"chip": c, "dates": d} for c, d in self.failures.items() if len(d) >= 2]
        chips.sort(key=lambda c: (-len(c["dates"]), c["chip"]))
        return {"as_of": self.now, "chips": chips}

    def active_incident(self) -> int | None:
        return self.incidents[-1].id if self.incidents and self.incidents[-1].active else None

    def snapshot(self) -> dict:
        return {
            "day_start": midnight(self.now),
            "bins": self._bins(self.bins),
            "incidents": [i.view() for i in self.incidents],
            "warnings": [w.view() for w in self.warnings],
            "repeat_chips": self.repeat_chips()["chips"],
        }
