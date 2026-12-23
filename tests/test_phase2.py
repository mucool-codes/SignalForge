from datetime import datetime, timedelta

import numpy as np
import polars as pl

from signalforge.correlation.episodes import build_episodes
from signalforge.correlation.signals import score_signal
from signalforge.features.hdfs_vectors import _stratified_split
from signalforge.models.evaluation import best_threshold, score
from signalforge.models.hdfs_detect import signature_purity

T0 = datetime(2005, 6, 1)


def test_stratified_split_keeps_anomaly_share():
    y = np.array([True] * 100 + [False] * 900)
    parts = _stratified_split(y, {"train": 0.6, "validation": 0.2, "test": 0.2}, seed=1)
    df = pl.DataFrame({"y": y, "split": parts})
    shares = df.group_by("split").agg(pl.col("y").mean())["y"].to_list()
    assert all(abs(s - 0.1) < 1e-9 for s in shares)
    assert df["split"].value_counts().sort("split")["count"].to_list() == [200, 600, 200]


def test_threshold_and_scores():
    y = np.array([False, False, True, True])
    s = np.array([0.1, 0.4, 0.35, 0.9])
    t = best_threshold(y, s)
    r = score(y, s, t)
    assert r["recall"] == 1.0 and r["fp"] == 1


def test_signature_purity_spots_rule_labels():
    df = pl.DataFrame(
        {"t1": [1, 1, 0, 0], "t2": [0, 0, 1, 1], "is_anomaly": [True, True, False, False]}
    )
    assert signature_purity(df)["share_blocks_with_pure_signature"] == 1.0


def test_episodes_group_alerts_after_quiet_gap(tmp_path):
    times = [T0, T0 + timedelta(seconds=1), T0 + timedelta(minutes=45)]
    pl.DataFrame(
        {"timestamp": times, "node": ["a", "b", "c"], "label": ["X"] * 3, "is_alert": [True] * 3}
    ).write_parquet(tmp_path / "lines.parquet")
    ep = build_episodes(tmp_path / "lines.parquet", 30, "2005-07-01", "2005-08-01")
    assert ep["alert_lines"].to_list() == [2, 1]
    assert ep["split"].to_list() == ["train", "train"]


def test_signal_counts_only_warnings_with_lead_time():
    ep = pl.DataFrame(
        {
            "episode": [1, 2],
            "start": [T0 + timedelta(hours=1), T0 + timedelta(hours=5)],
            "end": [T0 + timedelta(hours=1), T0 + timedelta(hours=5)],
        }
    )
    times = pl.DataFrame(
        {
            "signal": ["early", "too_late", "nothing_after"],
            "t": [
                T0 + timedelta(minutes=30),  # 30 min before episode 1: a real warning
                T0 + timedelta(hours=5) - timedelta(minutes=2),  # only 2 min of warning
                T0 + timedelta(hours=8),  # no episode follows
            ],
        }
    )
    out = score_signal(times, ep, ("2005-06-01", "2005-06-02"), 60, 5, 30, base_rate=0.1)
    got = {r["signal"]: r for r in out.iter_rows(named=True)}
    assert got["early"]["precision"] == 1.0 and got["early"]["episodes_warned"] == 1
    assert got["too_late"]["precision"] == 0.0 and got["too_late"]["episodes_warned"] == 0
    assert got["nothing_after"]["precision"] == 0.0
