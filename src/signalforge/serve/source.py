"""Old log lines, handed out in time order, and a saved engine for every midnight.

Jumping to a moment means: load the engine saved at that midnight, then feed it the lines up
to the moment. The checkpoints come from streaming the whole log once, which is also how we
prove that the live engine agrees with the offline results.
"""

import pickle
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import polars as pl

from signalforge.serve.engine import DAY, Engine, midnight


class LogSource:
    def __init__(self, lines: Path):
        node = pl.col("node")
        self.scan = pl.scan_parquet(lines).select(
            pl.col("timestamp").alias("t"),
            "line_no",
            "node",
            pl.when(node.str.contains(r"^R\d\d-")).then(node.str.slice(0, 3)).alias("rack"),
            "is_alert",
            "template_id",
            "message",
        )
        self.first, self.last = self.scan.select(
            pl.col("t").min().alias("a"), pl.col("t").max().alias("b")
        ).collect().row(0)  # fmt: skip
        self.day = lru_cache(maxsize=3)(self._day)

    def _day(self, day: datetime) -> pl.DataFrame:
        rows = self.scan.filter((pl.col("t") >= day) & (pl.col("t") < day + DAY)).collect()
        return rows.sort("t", "line_no")

    def between(self, a: datetime, b: datetime) -> pl.DataFrame:
        """Lines in [a, b), sorted."""
        parts, day = [], midnight(a)
        while day < b:
            parts.append(self.day(day))
            day += DAY
        return pl.concat(parts).filter((pl.col("t") >= a) & (pl.col("t") < b))


def build_checkpoints(source: LogSource, engine: Engine, out: Path) -> tuple[list, list]:
    """Stream the whole log a day at a time. Returns every warning and incident at the end."""
    saved, warnings, incidents = {}, {}, {}
    end = midnight(source.last) + DAY
    while engine.now < end:
        saved[engine.now] = pickle.dumps(engine)
        for name, data in engine.advance(source.day(engine.now), engine.now + DAY):
            if name in ("warning", "incident"):
                (warnings if name == "warning" else incidents)[data["id"]] = data
    out.write_bytes(pickle.dumps(saved))
    return list(warnings.values()), list(incidents.values())


def load_checkpoints(silver: Path, gold: Path, models_cfg: dict) -> "Checkpoints":
    """Open the saved midnights, building them first if they are missing or out of date."""
    lines, path = silver / "bgl_full.parquet", gold / "live_checkpoints.pkl"
    precursors, code = gold / "bgl_precursors.parquet", Path(__file__).with_name("engine.py")
    source = LogSource(lines)
    newest = max(p.stat().st_mtime for p in (lines, precursors, code))
    if not path.exists() or path.stat().st_mtime < newest:
        print("Preparing the replay (once, a few seconds)...")
        rule = pl.read_parquet(precursors).filter("kept")["template_id"].to_list()
        b = models_cfg["bgl"]
        engine = Engine(
            source.first,
            rule,
            gap=b["episode_gap_minutes"],
            lookback=b["lookback_minutes"],
            min_lead=b["min_lead_minutes"],
            horizon=models_cfg["predict"]["horizon_minutes"],
        )
        build_checkpoints(source, engine, path)
    return Checkpoints(path, source)


class Checkpoints:
    def __init__(self, path: Path, source: LogSource):
        self.saved: dict[datetime, bytes] = pickle.loads(path.read_bytes())
        self.source = source
        self.first, self.last = min(self.saved), max(self.saved) + DAY - timedelta(seconds=1)

    def at(self, t: datetime) -> Engine:
        t = min(max(t, self.first), self.last)
        engine = pickle.loads(self.saved[midnight(t)])
        if t > engine.now:
            engine.advance(self.source.between(engine.now, t), t)
        return engine
