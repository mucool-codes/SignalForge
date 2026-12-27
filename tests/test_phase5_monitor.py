"""Drift scores behave, and retraining only learns from the past."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from signalforge.monitor import drift, retrain

T0 = datetime(2005, 6, 1)


def test_psi_is_small_for_the_same_shape_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert drift.psi(a, rng.normal(size=5000)) < 0.02
    assert drift.psi(a, rng.normal(3, 1, size=5000)) > 1
    assert np.isfinite(drift.psi(np.zeros(100), np.ones(100)))


def steps(days: int, shift_after: int) -> pl.DataFrame:
    n = days * 48
    rng = np.random.default_rng(1)
    t = [T0 + timedelta(minutes=30 * i) for i in range(n)]
    x = rng.normal(size=n) + np.where(np.arange(n) >= shift_after * 48, 5, 0)
    return pl.DataFrame({"t": t, "x": x, "tpl_1": x, "hour_sin": x})


def test_only_the_shifted_week_is_different():
    df = steps(56, shift_after=49)
    end = T0 + timedelta(days=35)
    later = drift.weeks(end, T0 + timedelta(days=56))
    out, limit = drift.verdicts(drift.weekly_drift(df, end, later))
    assert out.filter("different")["week"].to_list() == [T0 + timedelta(days=49)]
    assert drift.inputs(df.columns) == ["x"]


def test_unseen_messages(tmp_path):
    t = [T0 + timedelta(days=d) for d in range(21)]
    ids = [1] * 14 + [1, 1, 1, 8, 8, 9, 9]
    path = tmp_path / "l.parquet"
    pl.DataFrame({"timestamp": t, "template_id": ids}).write_parquet(path)
    w = drift.weeks(T0, T0 + timedelta(days=21))
    out = drift.unseen_messages(path, w[:2], w[2:])
    assert out["unseen_kinds"].to_list() == [0, 0, 2]
    assert out["different"].to_list() == [False, False, True]


def test_retraining_trains_only_on_the_past():
    """A spy model records the latest time it was trained on."""
    n = 150 * 24
    t = [T0 + timedelta(hours=i) for i in range(n)]
    episodes = pl.DataFrame(
        {
            "episode": range(1, 151),
            "start": [T0 + timedelta(days=d, minutes=30) for d in range(150)],
        }
    )
    nxt = [(i + 23) // 24 for i in range(n)]
    table = pl.DataFrame(
        {
            "t": t,
            "hours": np.arange(n, dtype=float),
            "target_minutes_to_next": [d * 1440.0 + 30 - i * 60 for i, d in enumerate(nxt)],
            "target_next_episode": [d + 1 for d in nxt],
        }
    )
    months = [T0 + timedelta(days=d) for d in (90, 120)]
    seen = []

    class Spy:
        def fit(self, x, y):
            assert 0 < y.mean() < 1
            seen.append((x.min(), x.max()))
            return self

        def predict_proba(self, x):
            return np.column_stack([x[:, 0] * 0, (x[:, 0] % 24 == 0).astype(float)])

    out, _ = retrain.compare(
        {m: table for m in months}, lambda df: ["hours"], episodes, {("spy", 0): Spy},
        t[-1], 1.0, 20, 5, 60,
    )  # fmt: skip
    lo, hi = zip(*seen, strict=True)
    assert max(hi) < 90 * 24  # 30 days before the last cut-off, which set the limit
    assert len(seen) == 1 + 2 + 2
    assert min(lo[-2:]) >= 40 * 24  # the "recent only" version forgets the old days
    assert out["caught"].min() >= 58 and out["false_per_day"].max() == 0
