"""The last hour of the log as an ordered list of events, for the LSTM and LoRA models.

Repeats of one template inside a 5-minute bin become one event with a count, otherwise a
single burst would push everything else out of the sequence.
"""

from pathlib import Path

import duckdb
import numpy as np
import polars as pl


def events(lines: Path, step: int = 5) -> pl.DataFrame:
    """One row per (bin, template): `ready` is when the bin closes and may be used."""
    return (
        duckdb.connect()
        .sql(
            f"""
            select time_bucket(interval {step} minute, timestamp) + interval {step} minute as ready,
                   template_id, min(timestamp) as t, count(*) as lines
            from read_parquet('{lines}') group by 1, 2 order by ready, t, template_id
            """
        )
        .pl()
    )


def last_events(ev: pl.DataFrame, steps: pl.Series, lookback: int, size: int):
    """For each step: row numbers in `ev` of its latest events (oldest first), -1 = empty."""
    ready = ev["ready"].dt.epoch("s").to_numpy()
    t = steps.dt.epoch("s").to_numpy()
    hi = np.searchsorted(ready, t, side="right")
    lo = np.maximum(np.searchsorted(ready, t - lookback * 60, side="right"), hi - size)
    idx = hi[:, None] - np.arange(size, 0, -1)[None, :]
    return np.where(idx >= lo[:, None], idx, -1)
