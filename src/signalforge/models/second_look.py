"""Phase 3b: score the test months a second time, with every choice already made.

We had already seen Phase 3 results on these months, so this is weaker evidence than a
first look. Nothing here selects a model: every seed is reported.
"""

from pathlib import Path

import numpy as np
import polars as pl

from signalforge.models.bgl_predict import Task, scorer


def score(gold: Path, task: Task, episodes: pl.DataFrame, targets: list[float]) -> pl.DataFrame:
    """One row per saved model and target. Limits come from validation only."""
    val, test = (scorer(task, episodes, s) for s in ("validation", "test"))
    files = [
        f
        for f in sorted((gold / "bgl_scores").glob("*.parquet"))
        if f.stem not in ("lstm", "lora")  # seed 42 below is that same run
    ] + sorted((gold / "bgl_seeds").glob("*.parquet"))
    rng = np.random.default_rng(0)
    rows = []
    for f in files:
        s = pl.read_parquet(f)
        v, x = (s.filter(pl.col("split") == k)["score"].to_numpy() for k in ("validation", "test"))
        limits = [1.0] * len(targets) if f.stem == "rule" else val.thresholds(v, targets)
        for target, thr in zip(targets, limits, strict=True):
            r = test.at(x, thr)
            runs = [test.random_caught(r["alarms"], rng) for _ in range(300)]
            rows.append(
                {
                    "model": f.stem,
                    "family": f.stem.rsplit("_", 1)[0] if f.parent.name == "bgl_seeds" else f.stem,
                    "target": target,
                    **r,
                    "luck": float(np.mean([n >= r["caught"] for n in runs])),
                    "luck_caught": float(np.mean(runs)),
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None)


def seed_summary(table: pl.DataFrame) -> pl.DataFrame:
    """Per family and target: the range over seeds, and how often a seed beat the rule."""
    rule = table.filter(pl.col("model") == "rule")["caught"][0]
    return (
        table.group_by("family", "target")
        .agg(
            pl.len().alias("runs"),
            pl.col("caught").min().alias("caught_min"),
            pl.col("caught").median().alias("caught_median"),
            pl.col("caught").max().alias("caught_max"),
            (pl.col("caught") > rule).sum().alias("beat_rule"),
            pl.col("luck_caught").mean().alias("luck_caught"),
            pl.col("false_per_day").median().alias("false_median"),
            (pl.col("false_per_day") <= 1).sum().alias("within_budget"),
        )
        .sort("family", "target", descending=[False, True])
    )
