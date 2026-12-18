from datetime import datetime

import polars as pl

from signalforge.ingest import bgl, hdfs
from signalforge.ingest.bronze import build_bronze
from signalforge.ingest.lines import scan_lines
from signalforge.quality import check_bronze


def test_bgl_parse_splits_fields_and_labels(bgl_log):
    df = bgl.parse(scan_lines(bgl_log)).collect()
    assert df["parsed"].to_list() == [True, True, False, True, False]
    first, second = df.row(0, named=True), df.row(1, named=True)
    assert first["is_alert"] is False and second["is_alert"] is True
    assert second["label"] == "KERNDTLB"
    assert second["level"] == "FATAL"
    assert first["node"] == "R02-M1-N0-C:J12-U11"
    assert first["timestamp"] == datetime(2005, 6, 3, 15, 42, 50, 675872)
    assert first["message"] == "instruction cache parity error corrected"


def test_bgl_line_without_node_keeps_fields_aligned(bgl_log):
    row = bgl.parse(scan_lines(bgl_log)).collect().row(3, named=True)
    assert row["node"] is None
    assert (row["type"], row["component"], row["level"]) == ("RAS", "KERNEL", "FATAL")
    assert row["message"] == "Kill job 20251 timed out. Block freed."
    assert row["timestamp"] == datetime(2005, 6, 21, 21, 52, 10, 214285)


def test_hdfs_parse_extracts_block_ids(hdfs_log):
    df = hdfs.parse(scan_lines(hdfs_log)).collect()
    assert df["parsed"].to_list() == [True, True, False]
    assert df["block_ids"][1].to_list() == ["blk_-6952295868487656571"]
    assert df["component"][0] == "dfs.DataNode$PacketResponder"
    assert df["timestamp"][0] == datetime(2008, 11, 9, 20, 36, 15)


def test_failed_lines_are_saved_not_dropped(bgl_log, tmp_path):
    paths = build_bronze("bgl", bgl_log, tmp_path / "bronze", tag="test")
    failed = pl.read_parquet(paths["failed"])
    assert failed["line_no"].to_list() == [3, 5]
    assert failed["raw"][0] == "this line is broken"
    assert pl.read_parquet(paths["good"]).height == 3


def test_quality_check_fails_when_too_many_lines_break(bgl_log, tmp_path):
    paths = build_bronze("bgl", bgl_log, tmp_path / "bronze", tag="test")
    strict = check_bronze("bgl", paths["good"], paths["failed"], max_parse_failure_rate=0.01)
    assert not strict.passed
    assert strict.metrics["alert_lines"] == 1
    loose = check_bronze("bgl", paths["good"], paths["failed"], max_parse_failure_rate=0.5)
    assert loose.passed
