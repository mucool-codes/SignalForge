"""The agents' tools: plain SQL over the log, no LLM.

Two walls protect the answers:
- time: every query reads only lines before `as_of`;
- labels: the `label` and `is_alert` columns of the current window are never shown. Types of
  *past* incidents are, as an operator's incident history would have them.
"""

import pickle
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from signalforge.agents.state import Evidence

BAD = "('FATAL', 'SEVERE', 'FAILURE', 'ERROR')"


def type_of(cfg: dict) -> dict[str, str]:
    return {lab: k for k, v in cfg["incident_types"].items() for lab in v["labels"]}


def build_history(silver: Path, gold: Path, minutes: int) -> Path:
    """Templates seen in the first minutes of every incident, for the similarity search."""
    out = gold / "bgl_incident_templates.parquet"
    duckdb.connect().execute(
        f"""copy (
            select e.episode::int as episode, e.start, e."end", e.first_type, e.first_node,
                   e.nodes, list(distinct l.template_id) as templates
            from read_parquet('{gold / "bgl_episodes.parquet"}') e
            join read_parquet('{silver / "bgl_full.parquet"}') l
              on l.timestamp >= e.start and l.timestamp <= e.start + interval {minutes} minute
            group by all) to '{out}' (format parquet)"""
    )
    return out


class Toolbox:
    def __init__(self, as_of: datetime, silver: Path, gold: Path, cfg: dict):
        self.as_of, self.gold, self.cfg = as_of, gold, cfg
        self.lines_path = silver / "bgl_full.parquet"
        self.start = as_of - timedelta(minutes=cfg["window_minutes"])
        self.recent = as_of - timedelta(minutes=cfg["recent_minutes"])
        self.evidence: list[Evidence] = []
        self.con = duckdb.connect()
        since = as_of - timedelta(days=cfg["compare_days"])
        # The only log table the tools know. No label columns, nothing at or after as_of.
        self.con.execute(
            f"""create temp table log as
                select timestamp as t, node, split_part(node, '-', 1) as rack, component, level,
                       message, template_id
                from read_parquet('{silver / "bgl_full.parquet"}')
                where timestamp >= '{since}' and timestamp < '{as_of}'"""
        )
        self.con.execute(
            f"create temp view names as select * from "
            f"read_parquet('{silver / 'bgl_full_templates.parquet'}')"
        )
        self.con.execute(
            f"""create temp table history as
                select * from read_parquet('{gold / "bgl_incident_templates.parquet"}')
                where "end" < '{self.start}'"""
        )

    def rows(self, sql: str) -> list[tuple]:
        return self.con.execute(sql).fetchall()

    def add(self, tool: str, text: str) -> str:
        for e in self.evidence:  # the same question twice is the same evidence
            if e.tool == tool and e.text == text:
                return f"[{e.id}] (seen before)\n{text}"
        self.evidence.append(Evidence(id=f"E{len(self.evidence) + 1}", tool=tool, text=text))
        return f"[{self.evidence[-1].id}]\n{text}"

    # --- Parser
    def activity(self) -> str:
        n, tpl, nodes = self.rows(
            f"""select count(*), count(distinct template_id), count(distinct node)
                from log where t >= '{self.start}'"""
        )[0]
        levels = self.rows(
            f"select level, count(*) from log where t >= '{self.start}' group by 1 order by 2 desc"
        )
        usual = self.rows(
            f"""select median(n) from (
                  select hours.h, count(log.t) as n
                  from (select unnest(generate_series(1, {self.cfg["compare_days"] * 24 - 1})) h)
                       hours
                  left join log on log.t >= timestamp '{self.as_of}' - to_hours(hours.h::int + 1)
                               and log.t < timestamp '{self.as_of}' - to_hours(hours.h::int)
                  group by 1)"""
        )[0][0]
        return self.add(
            "activity",
            f"From {self.start:%Y-%m-%d %H:%M} to {self.as_of:%Y-%m-%d %H:%M}: {n} log lines, "
            f"{tpl} different message templates, {nodes} different nodes. "
            f"A typical hour in the week before had {usual:.0f} lines.\nLines per level: "
            + (", ".join(f"{a} {b}" for a, b in levels) or "none"),
        )

    # --- Analyst
    def unusual(self) -> str:
        days = self.cfg["compare_days"]
        rows = self.rows(
            f"""with now as (
                  select template_id, count(*) n, min(t) first, max(t) last, any_value(level) level,
                         count(distinct node) nodes, count(distinct rack) racks
                  from log where t >= '{self.start}' group by 1),
                before as (
                  select template_id, count(distinct date_trunc('hour', t)) as seen
                  from log where t < '{self.start}' group by 1)
                select template_id, n, first, last, level, nodes, racks, coalesce(seen, 0),
                       template
                from now left join before using (template_id) join names using (template_id)
                order by (level in {BAD}) desc, coalesce(seen, 0), n desc limit 10"""
        )
        text = "\n".join(
            f"template {r[0]} ({r[4]}): {r[1]} lines on {r[5]} nodes in {r[6]} racks, "
            f"first {r[2]:%H:%M:%S}, last {r[3]:%H:%M:%S}, seen in {r[7]} of the "
            f"{days * 24} hours before | {r[8][:140]}"
            for r in rows
        )
        return self.add("unusual_messages", text or "No log lines in this hour.")

    def error_history(self) -> dict[int, tuple[int, int]]:
        """For each recent error template: how many separate times it appeared before, and how
        many of those were within 10 minutes of the start of an incident. Past only."""
        ids = [
            r[0]
            for r in self.rows(
                f"""select template_id from log where t >= '{self.start}' and level in {BAD}
                    group by 1 order by max(t) desc limit 12"""
            )
        ]
        if not ids:
            return {}
        rows = self.rows(
            f"""with l as (
                  select template_id, timestamp as t from read_parquet('{self.lines_path}')
                  where timestamp < '{self.start}'
                    and template_id in ({",".join(map(str, ids))})),
                g as (select *, coalesce(t - lag(t) over (partition by template_id order by t)
                               > interval 60 minute, true) as fresh from l),
                bursts as (select template_id, t from g where fresh)
                select b.template_id, count(*), count(*) filter (exists (
                    select 1 from history h where h.start between b.t - interval 10 minute
                                                         and b.t + interval 10 minute))
                from bursts b group by 1"""
        )
        seen = {r[0]: r[1:] for r in rows}
        return {t: seen.get(t, (0, 0)) for t in ids}

    def track_record(self) -> str:
        """The error history as evidence for the LLM."""
        text = "\n".join(
            f"template {t}: appeared {n} separate times before, {hits} of them as an incident began"
            if n
            else f"template {t}: never seen before"
            for t, (n, hits) in self.error_history().items()
        )
        return self.add("track_record", text or "No error messages in this hour.")

    def track_share(self) -> float:
        """The highest share among the recent errors. The +1 keeps an error seen once or twice
        from counting as proof."""
        return max((hits / (n + 1) for n, hits in self.error_history().values()), default=0.0)

    # --- Correlation
    def locations(self, template_ids: list[int] | None = None) -> str:
        """Racks and nodes writing the given templates (default: errors rare in the past week)."""
        ids = template_ids or self.rare_errors()
        if not ids:
            return self.add("locations", "No rare error messages, so no location stands out.")
        chosen = ",".join(str(int(i)) for i in ids)
        rows = self.rows(
            f"""select rack, count(*) n, count(distinct node), arg_max(node, t)
                from log where t >= '{self.start}' and template_id in ({chosen})
                  and node like 'R__%' group by 1 order by 2 desc limit 8"""
        )
        text = "\n".join(
            f"rack {r}: {n} lines from {k} nodes, latest from {node}" for r, n, k, node in rows
        )
        return self.add(
            "locations",
            f"Where templates {chosen} were written:\n"
            + (text or "These messages name no rack (they come from the control system)."),
        )

    def rare_errors(self) -> list[int]:
        return [
            r[0]
            for r in self.rows(
                f"""with b as (select template_id, count(distinct date_trunc('hour', t)) as seen
                               from log where t < '{self.start}' group by 1)
                    select template_id from log left join b using (template_id)
                    where t >= '{self.recent}' and level in {BAD} and coalesce(seen, 0) <= 24
                    group by 1, seen order by coalesce(seen, 0) limit 5"""
            )
        ]

    def matches(self, k: int = 3) -> list[dict]:
        """Past incidents whose opening minutes look like the last minutes. Rare shared
        templates count most (cosine similarity with inverse-frequency weights)."""
        hours = self.cfg["compare_days"] * 24
        now = {
            r[0]
            for r in self.rows(f"select distinct template_id from log where t >= '{self.recent}'")
        }
        common = dict(
            self.rows(
                f"""select template_id, count(distinct date_trunc('hour', t)) from log
                    where t < '{self.start}' group by 1"""
            )
        )

        def weight(t: int) -> float:
            return float(np.log((hours + 1) / (common.get(t, 0) + 1))) + 0.05

        size = np.sqrt(sum(weight(t) ** 2 for t in now)) or 1.0
        out = []
        for ep, start, label, node, nodes, tpl in self.rows(
            "select episode, start, first_type, first_node, nodes, templates from history"
        ):
            shared = [t for t in tpl if t in now]
            norm = np.sqrt(sum(weight(t) ** 2 for t in tpl)) or 1.0
            sim = sum(weight(t) ** 2 for t in shared) / (size * norm)
            out.append(
                {
                    "episode": ep,
                    "start": start,
                    "type": type_of(self.cfg).get(label, "none"),
                    "node": node,
                    "nodes": nodes,
                    "similarity": float(sim),
                    "shared": sorted(shared, key=weight, reverse=True)[:3],
                }
            )
        return sorted(out, key=lambda m: m["similarity"], reverse=True)[:k]

    def similar(self) -> str:
        found = [m for m in self.matches() if m["similarity"] > 0]
        text = "\n".join(
            f"incident {m['episode']} on {m['start']:%Y-%m-%d}: similarity {m['similarity']:.2f}, "
            f"type {m['type']}, {m['nodes']} nodes, shared templates {m['shared']}"
            for m in found
        )
        return self.add("similar_incidents", text or "No past incident shares any message.")

    # --- Predictor
    def forecast(self) -> str:
        """What the Phase 2 rule and the Phase 3 model said earlier in this hour. The last 10
        minutes are left out: once an incident runs, there is nothing left to predict."""
        end = self.as_of - timedelta(minutes=10)
        steps = pl.read_parquet(self.gold / "bgl_windows_60.parquet").filter(
            (pl.col("t") >= self.start) & (pl.col("t") <= end) & pl.col("quiet")
        )
        if steps.is_empty():
            return self.add("forecast", "No forecast: an earlier incident was still active.")
        kept = pl.read_parquet(self.gold / "bgl_precursors.parquet").filter("kept")
        cols = [c for c in (f"tpl_{t}" for t in kept["template_id"]) if c in steps.columns]
        rule = bool(steps.select(pl.max_horizontal(cols) > 0).to_series().any())
        bundle = pickle.loads((self.gold / "bgl_lightgbm.pkl").read_bytes())
        risk = bundle["model"].predict_proba(steps.select(bundle["features"]).to_numpy())[:, 1]
        return self.add(
            "forecast",
            f"Warning rule: {'fired' if rule else 'did not fire'}. "
            f"LightGBM risk peaked at {risk.max() * 100:.1f}% (an average moment is 10.9%). "
            "Weak evidence: on past months these forecasts caught about 5% of incidents.",
        )

    # --- Investigator
    def lines(self, template_id: int) -> str:
        """The latest raw lines of one template."""
        rows = self.rows(
            f"""select t, node, level, message from log
                where t >= '{self.start}' and template_id = {int(template_id)}
                order by t desc limit 5"""
        )
        text = "\n".join(f"{t:%H:%M:%S} {node} {lvl} {m[:200]}" for t, node, lvl, m in rows)
        return self.add("raw_lines", f"Template {int(template_id)}:\n" + (text or "no lines"))
