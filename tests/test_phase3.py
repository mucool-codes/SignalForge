from datetime import datetime, timedelta

import numpy as np
import polars as pl

from signalforge.features import bgl_windows as bw
from signalforge.features.bgl_sequences import events, last_events
from signalforge.models.alarms import AlarmScorer

T0 = datetime(2005, 6, 1)


def _log(path, hours=60, seed=0):
    rng = np.random.default_rng(seed)
    n = hours * 40
    t = sorted(T0 + timedelta(seconds=float(s)) for s in rng.uniform(0, hours * 3600, n))
    alert = rng.random(n) < 0.01
    pl.DataFrame(
        {
            "timestamp": t,
            "node": [f"R{i:02d}-M0-N0" for i in rng.integers(0, 8, n)],
            "level": rng.choice(["INFO", "ERROR", "FATAL"], n),
            "template_id": rng.integers(1, 6, n),
            "is_alert": alert,
        }
    ).write_parquet(path)
    return pl.read_parquet(path)


def test_features_do_not_change_when_the_future_changes(tmp_path):
    """The leakage test: rewrite everything after a cut, and no feature up to it may move."""
    lines = _log(tmp_path / "a.parquet")
    cut = T0 + timedelta(hours=40)
    past = lines.filter(pl.col("timestamp") < cut)
    future = _log(tmp_path / "x.parquet", seed=9).filter(pl.col("timestamp") >= cut)
    pl.concat([past, future]).write_parquet(tmp_path / "b.parquet")
    a = bw.build_windows(tmp_path / "a.parquet", [1, 2, 3], 60, 30)
    b = bw.build_windows(tmp_path / "b.parquet", [1, 2, 3], 60, 30)
    cols = ["t", "quiet", *bw.feature_names(a)]
    upto = pl.col("t") <= cut
    assert a.filter(upto).select(cols).equals(b.filter(upto).select(cols))
    # The test can fail: features after the cut do differ.
    assert not a.filter(~upto).select(cols).equals(b.filter(~upto).select(cols))


def test_targets_are_never_features(tmp_path):
    _log(tmp_path / "a.parquet")
    names = bw.feature_names(bw.build_windows(tmp_path / "a.parquet", [1], 60, 30))
    assert not [n for n in names if n.startswith("target_") or n in ("t", "quiet")]


def test_label_and_quiet_steps(tmp_path):
    times = [T0 + timedelta(minutes=1), T0 + timedelta(hours=3, minutes=2)]
    pl.DataFrame(
        {
            "timestamp": [*times, T0 + timedelta(hours=6)],
            "node": ["R00-M0"] * 3,
            "level": ["INFO", "FATAL", "INFO"],
            "template_id": [1, 2, 1],
            "is_alert": [False, True, False],
        }
    ).write_parquet(tmp_path / "a.parquet")
    df = bw.build_windows(tmp_path / "a.parquet", [1], 60, 30)
    y = df.with_columns(bw.label(df, 5, 60)).filter("y")["t"]
    # The episode starts at 03:02, so steps 02:05 to 02:55 are positive (02:57 at the latest).
    assert y.min() == T0 + timedelta(hours=2, minutes=5)
    assert y.max() == T0 + timedelta(hours=2, minutes=55)
    loud = df.filter(~pl.col("quiet"))["t"]
    assert loud.min() == T0 + timedelta(hours=3, minutes=5)
    assert loud.max() == T0 + timedelta(hours=3, minutes=30)


def test_alarms_mute_and_count_episodes_once():
    steps = pl.DataFrame(
        {
            "t": [T0 + timedelta(minutes=5 * i) for i in range(48)],
            "target_minutes_to_next": [120.0 - 5 * i if i <= 24 else np.inf for i in range(48)],
            "target_next_episode": [1 if i <= 24 else 2 for i in range(48)],
        }
    )
    s = AlarmScorer(steps, pl.DataFrame({"episode": [1]}), min_lead=5, horizon=60)
    scores = np.zeros(48)
    scores[[14, 15, 16, 40]] = 1  # three warnings 50 to 40 minutes ahead, one false alarm
    r = s.at(scores, 0.5)
    assert (r["alarms"], r["caught"], r["recall"]) == (2, 1, 1.0)
    assert r["lead_min"] == 50 and r["precision"] == 0.5


def test_sequences_only_hold_closed_bins_from_the_lookback(tmp_path):
    _log(tmp_path / "a.parquet", hours=10)
    ev = events(tmp_path / "a.parquet")
    t = pl.Series([T0 + timedelta(hours=5)])
    rows = last_events(ev, t, lookback=60, size=200)[0]
    used = ev[rows[rows >= 0]]
    assert used.height > 0
    assert used["t"].max() < t[0] and used["ready"].max() <= t[0]
    assert used["t"].min() >= t[0] - timedelta(minutes=60)
