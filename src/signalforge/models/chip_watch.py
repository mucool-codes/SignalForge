"""Phase 3b: every midnight, list the chips most likely to fail in the next 24 hours.

An incident is caught when a chip that starts it is on that day's list. System-wide
incidents hit hundreds of I/O chips at once, so almost any list of I/O chips catches them:
scores are therefore kept apart for incidents that start on one chip, and compared with
random I/O chips.
"""

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from signalforge.features.bgl_chips import ChipFeatures


def rule(f: ChipFeatures, x: np.ndarray) -> np.ndarray:
    """Rung 0: most alert days in the last 30 days, most recent alert first on ties."""
    i = f.names.index
    days, since = x[:, i("alert_days_30d")], x[:, i("days_since_alert")]
    return np.where(days > 0, days + 1 / np.maximum(since, 1), 0)


def baselines(f: ChipFeatures) -> dict:
    """The rule, and what luck gives with any chip or with I/O chips only."""
    io = f.names.index("io_chip")
    return {
        "rule": lambda x: rule(f, x),
        "random_chips": lambda x: np.zeros(len(x)),
        "random_io_chips": lambda x: x[:, io],
    }


def training_rows(f: ChipFeatures, days: range, target: str, negatives: int, seed: int):
    """All failing chips, plus two samples of healthy chips per day: `negatives` that had an
    alert in the last 30 days and `negatives` that had none. Without the first group a model
    almost never sees a chip with a bad history that stays healthy, and cannot rank such
    chips. Weights undo the uneven sampling.

    target "one_chip" learns only from incidents that start on one chip. "all" learns from
    every incident, each with the same total weight however many chips it hit."""
    rng = np.random.default_rng(seed)
    fails = f.log.failures
    if target == "one_chip":
        fails = fails.filter(pl.col("chips") == 1)
    xs, ys, ws = [], [], []
    for d in days:
        today = fails.filter(pl.col("day") == d)
        weight = np.zeros(len(f.log.chips))
        np.add.at(weight, today["chip"].to_numpy(), 1 / today["chips"].to_numpy())
        known = f.known(d)
        bad = np.flatnonzero((weight > 0) & known)
        x = f.day(d)
        history = x[:, f.names.index("alert_days_30d")] > 0
        rows, w = [bad], [weight[bad]]
        for group in (history, ~history):
            pool = np.flatnonzero((weight == 0) & known & group)
            if len(pool):
                pick = rng.choice(pool, min(negatives, len(pool)), replace=False)
                rows.append(pick)
                w.append(np.full(len(pick), len(pool) / len(pick)))
        rows = np.concatenate(rows)
        xs.append(x[rows])
        ys.append((np.arange(len(rows)) < len(bad)).astype(int))
        ws.append(np.concatenate(w))
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    w[y == 0] *= w[y == 1].sum() / w[y == 0].sum()  # both classes count the same
    return x, y, w


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=2000))


def boosting(seed: int):
    # One thread: LightGBM slows to a crawl when other jobs share the CPU.
    return lgb.LGBMClassifier(
        n_estimators=100, learning_rate=0.05, num_leaves=8, min_child_samples=20,
        colsample_bytree=0.5, subsample=0.7, subsample_freq=1, reg_lambda=10,
        random_state=seed, verbose=-1, n_jobs=1,
    )  # fmt: skip


def fit(name: str, x, y, w, seed: int, team: int = 10) -> list:
    if name == "logistic_regression":
        m = logistic()
        m.fit(x, y, logisticregression__sample_weight=w)
        return [m]
    return [boosting(seed + i).fit(x, y, sample_weight=w) for i in range(team)]


def predict(models: list, x: np.ndarray) -> np.ndarray:
    return np.mean([m.predict_proba(x)[:, 1] for m in models], axis=0)


def ranks(f: ChipFeatures, days: range, scorers: dict, seed: int) -> pl.DataFrame:
    """The place on each day's list of every chip that started an incident that day.
    Ties are broken at random; chips never seen before get no place."""
    rng = np.random.default_rng(seed)
    out = []
    for d in days:
        today = f.log.failures.filter(pl.col("day") == d)
        if today.is_empty():
            continue
        x, known = f.day(d), f.known(d)
        chip = today["chip"].to_numpy()
        for name, score in scorers.items():
            s = np.where(known, score(x), -np.inf)
            order = np.lexsort((rng.random(len(s)), -s))
            place = np.empty(len(s), dtype=int)
            place[order] = np.arange(1, len(s) + 1)
            out.append(
                today.with_columns(
                    model=pl.lit(name),
                    place=pl.Series(np.where(known[chip], place[chip], len(s) + 1)),
                )
            )
    return pl.concat(out)


def summary(r: pl.DataFrame, sizes=(20, 100, 500)) -> pl.DataFrame:
    """Incidents caught per model and list size, by kind of incident."""
    ep = r.group_by("model", "episode").agg(
        pl.col("place").min(), pl.col("chips").first(), pl.col("machine_check").any()
    )
    kind = (
        pl.when(pl.col("chips") > 1)
        .then(pl.lit("many chips"))
        .when(pl.col("machine_check"))
        .then(pl.lit("one chip, machine check"))
        .otherwise(pl.lit("one chip, other"))
    )
    return (
        ep.with_columns(kind=kind)
        .group_by("kind", "model")
        .agg(
            pl.len().alias("incidents"),
            *[(pl.col("place") <= s).sum().alias(f"top_{s}") for s in sizes],
        )
        .sort("kind", "model")
    )
