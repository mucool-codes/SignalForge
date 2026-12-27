"""Has the log stopped looking like the months the models learned from?

PSI (population stability index) compares two histograms: 0 means the same shape. The usual
advice "above 0.25 is a big change" fails here, because log data is bursty and even a normal
week differs a lot from the average. So every training week is first compared with the other
training weeks. A later week counts as different only if it is further from the training
months than every one of those weeks was.
"""

from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

BINS = 10
WEEK = timedelta(days=7)
CALENDAR = ("hour_sin", "hour_cos", "weekend")


def psi(reference: np.ndarray, new: np.ndarray, bins: int = BINS) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    a = np.bincount(np.searchsorted(edges, reference, side="left"), minlength=len(edges) + 1)
    b = np.bincount(np.searchsorted(edges, new, side="left"), minlength=len(edges) + 1)
    # Half a step in every bin, so an empty bin is a big change and not an infinite one.
    a, b = (a + 0.5) / (a + 0.5).sum(), (b + 0.5) / (b + 0.5).sum()
    return float(((b - a) * np.log(b / a)).sum())


def inputs(columns: list[str]) -> list[str]:
    """The models' summary inputs. Single messages are covered by `unseen_messages`."""
    skip = ("t", "quiet", "split", *CALENDAR)
    return [c for c in columns if c not in skip and "target_" not in c and "tpl_" not in c]


def weeks(first: datetime, last: datetime) -> list[tuple[datetime, datetime]]:
    out = []
    while first + WEEK <= last:
        out.append((first, first + WEEK))
        first += WEEK
    return out


def weekly_drift(steps: pl.DataFrame, train_end: datetime, later: list[tuple]) -> pl.DataFrame:
    """One row per week and input. Training weeks are compared with the other training weeks."""
    names = inputs(steps.columns)
    train = steps.filter(pl.col("t") < train_end)
    t = train["t"].to_numpy()
    x = train.select(names).to_numpy()
    rows = []

    def add(period, start, ref, new):
        rows.extend(
            {"period": period, "week": start, "input": n, "psi": psi(ref[:, j], new[:, j])}
            for j, n in enumerate(names)
        )

    first_day = train["t"].min().replace(hour=0, minute=0)
    for a, b in weeks(first_day, train_end):
        inside = (t >= np.datetime64(a)) & (t < np.datetime64(b))
        if inside.any():
            add("train", a, x[~inside], x[inside])
    for a, b in later:
        new = steps.filter((pl.col("t") >= a) & (pl.col("t") < b)).select(names).to_numpy()
        if len(new):
            add("later", a, x, new)
    return pl.DataFrame(rows)


def verdicts(drift: pl.DataFrame) -> tuple[pl.DataFrame, float]:
    """Weekly score = the average PSI over all inputs; the limit is the oddest training week."""
    score = (
        drift.group_by("period", "week")
        .agg(
            pl.col("psi").mean().alias("score"),
            pl.col("input").sort_by("psi", descending=True).first().alias("most_changed"),
        )
        .sort("week")
    )
    limit = score.filter(pl.col("period") == "train")["score"].max()
    return score.with_columns(different=pl.col("score") > limit), limit


def unseen_messages(lines: Path, train: list[tuple], later: list[tuple]) -> pl.DataFrame:
    """Share of each week's lines whose message template the training months never had. For a
    training week: templates that no other training week had."""
    con = duckdb.connect()
    src = f"read_parquet('{lines}')"
    lo, hi = train[0][0], train[-1][1]
    rows = []
    for period, spans in (("train", train), ("later", later)):
        for a, b in spans:
            n, new, kinds = con.execute(
                f"""with known as (
                      select distinct template_id from {src}
                      where timestamp >= '{lo}' and timestamp < '{hi}'
                        and not (timestamp >= '{a}' and timestamp < '{b}'))
                    select count(*), count(*) filter (k.template_id is null),
                           count(distinct l.template_id) filter (k.template_id is null)
                    from {src} l left join known k using (template_id)
                    where timestamp >= '{a}' and timestamp < '{b}'"""
            ).fetchone()
            rows.append(
                {"period": period, "week": a, "lines": n, "unseen_share": new / max(n, 1),
                 "unseen_kinds": kinds}
            )  # fmt: skip
    out = pl.DataFrame(rows)
    # Judge by the number of new kinds: one chatty new message can fill most of a week.
    limit = out.filter(pl.col("period") == "train")["unseen_kinds"].max()
    return out.with_columns(different=pl.col("unseen_kinds") > limit)
