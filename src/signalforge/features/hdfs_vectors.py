"""Gold layer for HDFS: one row per block, one column per template, holding counts.

This "event count vector" is how a block of text becomes numbers a model can use. Each
block also gets a fixed split (train, validation or test), stratified by label so every
part has the same share of anomalies.
"""

from pathlib import Path

import duckdb
import numpy as np
import polars as pl


def build_counts(silver_lines: Path, blocks: Path, out: Path, split: dict, seed: int) -> Path:
    con = duckdb.connect()
    counts = con.sql(
        f"""
        select block_id, template_id, count(*) as n
        from (select unnest(block_ids) as block_id, template_id
              from read_parquet('{silver_lines}'))
        group by all
        """
    ).pl()
    wide = counts.pivot(on="template_id", index="block_id", values="n").fill_null(0)
    wide = wide.rename({c: f"t{c}" for c in wide.columns if c != "block_id"})
    wide = wide.select(
        "block_id", *sorted((c for c in wide.columns if c != "block_id"), key=lambda c: int(c[1:]))
    )
    labels = pl.read_parquet(blocks).select("block_id", "is_anomaly")
    df = labels.join(wide, on="block_id", how="left").sort("block_id")
    df = df.with_columns(split=_stratified_split(df["is_anomaly"].to_numpy(), split, seed))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    return out


def _stratified_split(y: np.ndarray, split: dict, seed: int) -> pl.Series:
    rng = np.random.default_rng(seed)
    parts = np.empty(len(y), dtype=object)
    for label in (False, True):
        idx = rng.permutation(np.flatnonzero(y == label))
        n_train = int(len(idx) * split["train"])
        n_val = int(len(idx) * split["validation"])
        parts[idx[:n_train]] = "train"
        parts[idx[n_train : n_train + n_val]] = "validation"
        parts[idx[n_train + n_val :]] = "test"
    return pl.Series("split", parts.tolist(), dtype=pl.String)
