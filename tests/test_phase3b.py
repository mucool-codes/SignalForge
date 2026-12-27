from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from signalforge.correlation.episodes import build_episodes
from signalforge.features import bgl_chips as bc
from signalforge.models import alarm_margin as am
from signalforge.models import chip_watch as cw
from signalforge.models.alarms import AlarmScorer

T0 = datetime(2005, 6, 1)


def _log(path, days=40, seed=0):
    rng = np.random.default_rng(seed)
    n = days * 120
    t = sorted(T0 + timedelta(seconds=float(s)) for s in rng.uniform(0, days * 86400, n))
    chips = [
        f"R0{r}-M0-N{c}-{k}:J1{j}-U01"
        for r in range(2)
        for c in range(2)
        for k in "CI"
        for j in range(5)
    ]
    alert = rng.random(n) < 0.03
    pl.DataFrame(
        {
            "timestamp": t,
            "node": rng.choice(chips, n),
            "template_id": rng.integers(1, 6, n),
            "is_alert": alert,
            "label": np.where(alert, rng.choice(["KERNMC", "KERNSOCK"], n), "-"),
        }
    ).write_parquet(path)
    return pl.read_parquet(path)


def _features(path, seed=0):
    ep = build_episodes(path, 30, "2005-07-01", "2005-07-05")
    return bc.ChipFeatures(bc.load(path, ep, "2005-07-01", min_chips=2))


def test_chip_features_do_not_change_when_the_future_changes(tmp_path):
    """The leakage test: rewrite the log from midnight on; that day's features stay the same."""
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    lines, cut = _log(a), T0 + timedelta(days=33)
    future = _log(tmp_path / "x.parquet", seed=9).filter(pl.col("timestamp") >= cut)
    pl.concat([lines.filter(pl.col("timestamp") < cut), future]).write_parquet(b)
    fa, fb = _features(a), _features(b)
    assert fa.log.chips == fb.log.chips and fa.names == fb.names
    assert np.array_equal(fa.day(33), fb.day(33))
    assert fa.day(33).any()
    # The test can fail: a day later the rewritten lines do count.
    assert not np.array_equal(fa.day(34), fb.day(34))


def test_rule_lists_the_chip_with_most_alert_days_first(tmp_path):
    f = _features_from_failures(tmp_path)
    s = cw.rule(f, f.day(10))
    assert f.log.chips[int(np.argmax(s))] == "R00-M0-N0-C:J10-U01"
    assert (s > 0).sum() == 2


def _features_from_failures(tmp_path):
    """Chip J10 fails on days 1 to 5, chip J11 on day 9, chip J12 only writes normal lines."""
    rows = [(d, "J10", True) for d in range(1, 6)] + [(9, "J11", True)]
    rows += [(d, "J12", False) for d in range(12)]
    rows += [(10, "J10", True)]
    pl.DataFrame(
        {
            "timestamp": [T0 + timedelta(days=d, hours=5) for d, _, _ in rows],
            "node": [f"R00-M0-N0-C:{j}-U01" for _, j, _ in rows],
            "template_id": [1] * len(rows),
            "is_alert": [a for *_, a in rows],
            "label": ["KERNMC" if a else "-" for *_, a in rows],
        }
    ).sort("timestamp").write_parquet(tmp_path / "f.parquet")
    return _features(tmp_path / "f.parquet")


def test_ranks_and_summary(tmp_path):
    f = _features_from_failures(tmp_path)
    r = cw.ranks(f, range(10, 11), {"rule": lambda x: cw.rule(f, x)}, seed=0)
    assert r["place"].to_list() == [1]
    row = cw.summary(r, sizes=(1,)).row(0, named=True)
    assert (row["kind"], row["incidents"], row["top_1"]) == ("one chip, machine check", 1, 1)


def test_chips_never_seen_before_cannot_be_caught(tmp_path):
    f = _features_from_failures(tmp_path)
    r = cw.ranks(f, range(1, 2), {"rule": lambda x: np.ones(len(x))}, seed=0)
    assert r["place"].to_list() == [len(f.log.chips) + 1]


def test_training_weights_undo_the_sampling(tmp_path):
    _log(tmp_path / "a.parquet")
    f = _features(tmp_path / "a.parquet")
    _, y, w = cw.training_rows(f, range(5, 30), "all", 3, 0)
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())


def test_thresholds_match_one_at_a_time():
    rng = np.random.default_rng(0)
    steps = pl.DataFrame(
        {
            "t": [T0 + timedelta(minutes=5 * i) for i in range(2000)],
            "target_minutes_to_next": [float(5 * (40 - i % 40)) for i in range(2000)],
            "target_next_episode": [i // 40 for i in range(2000)],
        }
    )
    s = AlarmScorer(steps, pl.DataFrame({"episode": list(range(50))}), 5, 60)
    x = rng.random(2000)
    assert s.thresholds(x, [4.0, 1.0]) == [s.threshold(x, 4.0), s.threshold(x, 1.0)]


def test_margin_periods_and_choice():
    p = list(am.periods("2005-07-01", "2005-09-01", length=30, step=15))
    assert p == [(datetime(2005, 7, 1), datetime(2005, 7, 31), datetime(2005, 8, 30))]
    r = pl.DataFrame(
        {
            "target": [1.0, 1.0, 0.5, 0.5],
            "false_per_day": [1.4, 0.5, 0.9, 0.2],
            "caught": [3, 1, 2, 1],
            "episodes": [10, 10, 10, 10],
        }
    )
    assert am.choose(r, 1.0, 0.9)[0] == 0.5
    assert am.choose(r, 0.1, 0.9)[0] is None
