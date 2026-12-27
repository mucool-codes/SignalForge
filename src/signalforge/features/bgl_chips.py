"""Phase 3b: one row per (day, chip), for a daily watch list of chips likely to fail.

The list for a day is made at midnight, so features use only lines written before it.
The target is what happens that day: the chip writes an alert in the first minutes of a new
episode. Machine checks are the hardware faults Phase 3 missed most.

BGL has about 68,000 chips, so tables are built one day at a time.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

CHIP = "node like 'R__-M_-N%:J%'"
NEVER = 60  # "days since ..." is capped here
WINDOWS = (1, 7, 30)


@dataclass
class ChipLog:
    """Daily counts per chip. `day` columns are days after `first_day`."""

    first_day: date
    days: int
    chips: list[str]
    vocabulary: list[int]
    lines: pl.DataFrame  # day, chip, template (index in vocabulary, -1 = other), n
    alerts: pl.DataFrame  # day, chip, mc (was any of them a machine check)
    seen: np.ndarray  # first day each chip wrote anything
    failures: pl.DataFrame  # episode, start, day, chip, chips (how many), machine_check

    def index(self, day: date | str) -> int:
        day = date.fromisoformat(day) if isinstance(day, str) else day
        return (day - self.first_day).days


def load(lines: Path, episodes: pl.DataFrame, train_end: str, first_minutes: int = 10,
         min_lead: int = 5, min_chips: int = 30) -> ChipLog:  # fmt: skip
    con = duckdb.connect()
    con.execute(
        f"""create temp table l as
            select timestamp t, node, template_id, is_alert, label
            from read_parquet('{lines}') where {CHIP}"""
    )
    lo, hi = con.execute("select min(t), max(t) from l").fetchone()
    first = lo.date()
    con.execute(
        "create temp table chip as "
        "select node, (row_number() over (order by node) - 1)::int as c from "
        "(select distinct node from l)"
    )
    # Templates seen on enough different chips in the training months.
    vocabulary = [
        r[0]
        for r in con.execute(
            f"""select template_id from l where not is_alert and t < '{train_end}'
                group by 1 having count(distinct node) >= {min_chips} order by 1"""
        ).fetchall()
    ]
    day = f"date_diff('day', date '{first}', t::date)::int"
    normal = con.sql(
        f"""select {day} as day, c as chip, template_id, count(*)::int as n
            from l join chip using (node) where not is_alert group by all order by 1, 2, 3"""
    ).pl()
    slot = {t: i for i, t in enumerate(vocabulary)}
    normal = normal.with_columns(
        template=pl.col("template_id").replace_strict(slot, default=-1, return_dtype=pl.Int32)
    ).drop("template_id")
    alerts = con.sql(
        f"""select {day} as day, c as chip, bool_or(label = 'KERNMC') as mc
            from l join chip using (node) where is_alert group by all order by 1, 2"""
    ).pl()
    con.register("ep", episodes.select("episode", "start").to_arrow())
    failures = con.sql(
        f"""with f as (
              select episode, start, c as chip, bool_or(label = 'KERNMC') as machine_check
              from ep join l on is_alert and t between start and start + interval {first_minutes} minute
              join chip using (node) group by all)
            select episode, start, date_diff('day', date '{first}', start::date)::int as day, chip,
                   machine_check, count(*) over (partition by episode) as chips
            from f where epoch(start - date_trunc('day', start)) >= {min_lead * 60}
            order by episode, chip"""
    ).pl()
    seen = con.execute(
        f"select min({day}) d from l join chip using (node) group by c order by c"
    ).fetchnumpy()["d"]
    chips = [r[0] for r in con.execute("select node from chip order by c").fetchall()]
    days = (hi.date() - first).days + 1
    return ChipLog(first, days, chips, vocabulary, normal, alerts, np.asarray(seen), failures)


def _group_ids(names: list[str]) -> np.ndarray:
    return np.unique(names, return_inverse=True)[1]


class ChipFeatures:
    def __init__(self, log: ChipLog):
        self.log = log
        self.io = np.array(["-I:" in c for c in log.chips])
        self.card = _group_ids(
            [c.split("-")[0] + c.split("-")[1] + c.split("-")[2] for c in log.chips]
        )
        self.midplane = _group_ids([c[:6] for c in log.chips])
        self._lines = [a.to_numpy() for a in log.lines.select("day", "chip", "template", "n")]
        self._alerts = [a.to_numpy() for a in log.alerts.select("day", "chip", "mc")]
        self.names = (
            [f"lines_{w}d" for w in WINDOWS]
            + [f"alert_days_{w}d" for w in WINDOWS]
            + ["days_since_line", "days_since_alert", "machine_check_30d", "io_chip"]
            + ["card_alert_chips_7d", "midplane_alert_chips_7d", "card_lines_7d"]
            + [f"tpl_{t}_7d" for t in log.vocabulary]
        )

    def _slice(self, table, lo: int, hi: int):
        a, b = np.searchsorted(table[0], [lo, hi])
        return [c[a:b] for c in table]

    def day(self, d: int) -> np.ndarray:
        """Features of every chip at midnight before day `d` (days d-1 and earlier only)."""
        n = len(self.log.chips)
        x = np.zeros((n, len(self.names)), dtype=np.float32)
        put = {name: i for i, name in enumerate(self.names)}
        for w in WINDOWS:
            _, c, _, k = self._slice(self._lines, d - w, d)
            x[:, put[f"lines_{w}d"]] = np.log1p(np.bincount(c, k, n))
            _, c, _ = self._slice(self._alerts, d - w, d)
            x[:, put[f"alert_days_{w}d"]] = np.bincount(c, minlength=n)
        for name, table in (("line", self._lines), ("alert", self._alerts)):
            rows = self._slice(table, d - NEVER, d)
            last = np.full(n, d - NEVER)
            np.maximum.at(last, rows[1], rows[0])
            x[:, put[f"days_since_{name}"]] = d - last
        _, c, mc = self._slice(self._alerts, d - 30, d)
        x[:, put["machine_check_30d"]] = np.bincount(c, mc, n)
        x[:, put["io_chip"]] = self.io
        on = (x[:, put["alert_days_7d"]] > 0).astype(float)
        week = np.expm1(x[:, put["lines_7d"]])
        x[:, put["card_alert_chips_7d"]] = np.log1p(np.bincount(self.card, on)[self.card] - on)
        x[:, put["midplane_alert_chips_7d"]] = np.log1p(
            np.bincount(self.midplane, on)[self.midplane] - on
        )
        x[:, put["card_lines_7d"]] = np.log1p(np.bincount(self.card, week)[self.card] - week)
        _, c, t, k = self._slice(self._lines, d - 7, d)
        known = t >= 0
        counts = np.zeros((n, len(self.log.vocabulary)), dtype=np.float32)
        np.add.at(counts, (c[known], t[known]), k[known])
        x[:, len(self.names) - len(self.log.vocabulary) :] = np.log1p(counts)
        return x

    def known(self, d: int) -> np.ndarray:
        """Chips that had written something before day `d`. Others cannot be listed."""
        return self.log.seen < d


def day_date(log: ChipLog, d: int) -> datetime:
    return datetime.combine(log.first_day, datetime.min.time()) + timedelta(days=d)
