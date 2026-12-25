"""BGL gold layer: one row every 5 minutes, with features from the past and a label from
the future.

At step time t:
    features  use only lines with timestamp < t
    label     a new alert episode starts in [t + min_lead, t + horizon)
    quiet     no alert line in the last `gap` minutes. Other steps are dropped: during an
              active incident there is nothing left to predict.

Columns starting with `target_` hold the future and must never be used as features.
"""

from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

NEVER = 60 * 24 * 14  # "minutes since ..." is capped at two weeks


def pick_vocabulary(lines: Path, train_end: str, min_bins: int = 10) -> list[int]:
    """Normal templates seen in at least `min_bins` different 5-minute steps of train."""
    rows = (
        duckdb.connect()
        .execute(
            f"""
            select template_id from read_parquet('{lines}')
            where not is_alert and timestamp < '{train_end}'
            group by 1
            having count(distinct time_bucket(interval 5 minute, timestamp)) >= {min_bins}
            order by 1
            """
        )
        .fetchall()
    )
    return [r[0] for r in rows]


def _rolling_sum(a: np.ndarray, w: int) -> np.ndarray:
    """Sum of the last w rows, including the current one."""
    c = np.concatenate([np.zeros((1, *a.shape[1:])), np.cumsum(a, axis=0, dtype=np.float64)])
    lo = np.maximum(np.arange(1, len(a) + 1) - w, 0)
    return c[1:] - c[lo]


def _minutes_since(events: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Minutes from the latest event strictly before each grid time."""
    if len(events) == 0:
        return np.full(len(grid), float(NEVER))
    i = np.searchsorted(events, grid, side="left") - 1
    out = (grid - events[np.maximum(i, 0)]) / 60
    return np.where(i >= 0, np.minimum(out, NEVER), NEVER)


def build_windows(
    lines: Path, vocabulary: list[int], lookback: int, gap: int, step: int = 5
) -> pl.DataFrame:
    con = duckdb.connect()
    src = f"read_parquet('{lines}')"
    lo, hi = con.execute(f"select min(timestamp), max(timestamp) from {src}").fetchone()
    origin = datetime(lo.year, lo.month, lo.day)
    n = int((hi - origin) / timedelta(minutes=step)) + 1
    # A line at 10:03 lands in the bin that closes at 10:05, so step 10:05 may use it.
    bin_ = f"floor(epoch(timestamp - timestamp '{origin}') / {step * 60})::int"
    grid = np.arange(1, n + 1) * step * 60.0  # seconds after origin
    w = max(lookback // step, 1)
    day = 24 * 60 // step

    ids = {t: j for j, t in enumerate(vocabulary)}
    counts = np.zeros((n, len(vocabulary)), dtype=np.float32)
    tpl = con.execute(
        f"""select {bin_} b, template_id, count(*) from {src} where not is_alert
            group by 1, 2"""
    ).fetchnumpy()
    b, tid, c = (np.asarray(v) for v in tpl.values())
    known = np.isin(tid, vocabulary)
    counts[b[known], [ids[t] for t in tid[known]]] = c[known]

    base = con.sql(
        f"""select {bin_} b,
                   count(*) filter (not is_alert) as normal_lines,
                   count(*) filter (is_alert) as alert_lines,
                   count(*) filter (not is_alert and level in ('FATAL', 'FAILURE')) as fatal,
                   count(*) filter (not is_alert and level in ('ERROR', 'SEVERE')) as error,
                   count(*) filter (not is_alert and level = 'WARNING') as warning,
                   count(distinct node) filter (not is_alert) as nodes,
                   count(distinct template_id) filter (not is_alert) as templates
            from {src} group by 1"""
    ).pl()
    dense = {}
    for col in base.columns[1:]:
        dense[col] = np.zeros(n)
        dense[col][base["b"].to_numpy()] = base[col].to_numpy()

    racks = con.execute(
        f"""select distinct {bin_} b, dense_rank() over (order by split_part(node, '-', 1)) - 1 r
            from {src} where not is_alert and node like 'R__-%'"""
    ).fetchnumpy()
    rack_on = np.zeros((n, int(racks["r"].max()) + 1 if len(racks["r"]) else 1), np.float32)
    rack_on[racks["b"].astype(int), racks["r"].astype(int)] = 1

    recent = _rolling_sum(counts, w)
    # Spike: this hour's count against the same template's own previous 24 hours.
    before = np.zeros_like(recent)
    before[w:] = _rolling_sum(counts, day)[:-w]
    usual = before / (day / w)
    spike = (recent - usual) / np.sqrt(usual + 1)

    f: dict[str, np.ndarray] = {}
    for name in ("normal_lines", "fatal", "error", "warning"):
        f[f"{name}_recent"] = np.log1p(_rolling_sum(dense[name], w))
        f[f"{name}_24h"] = np.log1p(_rolling_sum(dense[name], day))
    f["normal_lines_15m"] = np.log1p(_rolling_sum(dense["normal_lines"], 15 // step))
    f["nodes_recent"] = np.log1p(_rolling_sum(dense["nodes"], w))
    f["templates_recent"] = _rolling_sum(dense["templates"], w)
    f["racks_recent"] = (_rolling_sum(rack_on, w) > 0).sum(axis=1)
    f["spike_max"] = spike.max(axis=1, initial=0)
    f["spikes"] = (spike > 3).sum(axis=1)
    for j, t in enumerate(vocabulary):
        f[f"tpl_{t}"] = np.log1p(recent[:, j])

    alerts = (
        con.execute(
            f"""select epoch(timestamp - timestamp '{origin}') s from {src}
                where is_alert order by 1"""
        ).fetchnumpy()["s"]
    ).astype(float)
    new = np.diff(alerts, prepend=-np.inf) > gap * 60
    starts = alerts[new]
    f["min_since_alert"] = _minutes_since(alerts, grid)
    f["min_since_episode_start"] = _minutes_since(starts, grid)
    f["alert_lines_24h"] = np.log1p(_rolling_sum(dense["alert_lines"], day))
    for name, days in (("24h", 1), ("7d", 7)):
        f[f"episodes_{name}"] = np.searchsorted(starts, grid) - np.searchsorted(
            starts, grid - days * 86400
        )
    hour = (grid / 3600) % 24
    f["hour_sin"], f["hour_cos"] = np.sin(hour * np.pi / 12), np.cos(hour * np.pi / 12)
    f["weekend"] = np.array(
        [(origin + timedelta(seconds=s)).weekday() >= 5 for s in grid], dtype=float
    )

    nxt = np.searchsorted(starts, grid, side="left")
    to_next = np.where(
        nxt < len(starts), (starts[np.minimum(nxt, len(starts) - 1)] - grid) / 60, np.inf
    )
    quiet = f["min_since_alert"] > gap
    df = pl.DataFrame({k: v.astype(np.float32) for k, v in f.items()})
    return df.insert_column(
        0, pl.Series("t", [origin + timedelta(seconds=s) for s in grid]).dt.cast_time_unit("us")
    ).with_columns(
        quiet=pl.Series(quiet),
        target_minutes_to_next=pl.Series(to_next),
        target_next_episode=pl.Series(nxt + 1),  # episode numbers start at 1
    )


def feature_names(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("t", "quiet", "split") and "target_" not in c]


def label(df: pl.DataFrame, min_lead: int, horizon: int) -> pl.Series:
    m = df["target_minutes_to_next"]
    return ((m >= min_lead) & (m < horizon)).alias("y")


def split_steps(
    df: pl.DataFrame, train_end: str, validation_end: str, horizon: int
) -> dict[str, pl.DataFrame]:
    """Quiet steps per split. The last `horizon` minutes of each split are dropped, because
    their labels would look into the next split (or past the end of the log)."""
    a, b = datetime.fromisoformat(train_end), datetime.fromisoformat(validation_end)
    end = df["t"].max()
    first = df["t"].min() + timedelta(days=1)  # one day of history for the 24h features
    edges = {"train": (first, a), "validation": (a, b), "test": (b, end)}
    cut = timedelta(minutes=horizon)
    return {
        k: df.filter((pl.col("t") >= lo) & (pl.col("t") < hi - cut) & pl.col("quiet"))
        for k, (lo, hi) in edges.items()
    }
