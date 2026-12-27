"""Phase 3b: how much stricter than the budget should an alarm limit be?

Phase 3 set limits that gave 1 false alarm per day on validation, and got up to 1.8 on the
next months. Here the same thing is replayed inside the earlier months: train on the past,
set the limit on one 30-day block, count false alarms on the 30 days after it.
"""

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from signalforge.models.alarms import AlarmScorer
from signalforge.models.bgl_predict import Task


def periods(first: str, end: str, length: int = 30, step: int = 15):
    """(start of limit block, start of check block, end of check block), rolling forward."""
    t, stop = datetime.fromisoformat(first), datetime.fromisoformat(end)
    block = timedelta(days=length)
    while t + 2 * block <= stop:
        yield t, t + block, t + 2 * block
        t += timedelta(days=step)


def replay(task: Task, episodes: pl.DataFrame, models: dict, first: str, end: str, targets):
    """`models` maps a name to a function that returns an unfitted model. One row per
    model, period and target."""
    steps = pl.concat([task.parts["train"], task.parts["validation"]])
    cut = timedelta(minutes=task.horizon)
    rows = []
    for a, b, c in periods(first, end):

        def part(lo, hi):
            return steps.filter((pl.col("t") >= lo) & (pl.col("t") < hi - cut))  # noqa: B023

        def scorer(lo, hi):
            ep = episodes.filter((pl.col("start") >= lo) & (pl.col("start") < hi))
            return AlarmScorer(part(lo, hi), ep, task.min_lead, task.horizon)

        past = part(datetime.min, a)
        limit, check = scorer(a, b), scorer(b, c)
        y = AlarmScorer(past, episodes, task.min_lead, task.horizon).y
        for name, make in models.items():
            m = make().fit(past.select(task.features).to_numpy(), y)
            s_limit, s_check = (
                m.predict_proba(part(*p).select(task.features).to_numpy())[:, 1]
                for p in ((a, b), (b, c))
            )
            for target, thr in zip(targets, limit.thresholds(s_limit, targets), strict=True):
                r = check.at(s_check, thr)
                rows.append(
                    {"model": name, "checked_from": b, "target": target, "caught": r["caught"],
                     "episodes": r["episodes"], "false_per_day": r["false_per_day"]}
                )  # fmt: skip
    return pl.DataFrame(rows)


def choose(r: pl.DataFrame, budget: float, share: float) -> tuple[float | None, pl.DataFrame]:
    """The loosest target that stays within `budget` in at least `share` of the replays."""
    t = (
        r.group_by("target")
        .agg(
            (pl.col("false_per_day") <= budget).mean().alias("kept_budget"),
            pl.col("false_per_day").mean().alias("mean_false_per_day"),
            pl.col("false_per_day").max().alias("worst"),
            (pl.col("caught").sum() / pl.col("episodes").sum()).alias("recall"),
        )
        .sort("target", descending=True)
    )
    ok = t.filter(pl.col("kept_budget") >= share)["target"].to_list()
    return (float(np.max(ok)) if ok else None), t
