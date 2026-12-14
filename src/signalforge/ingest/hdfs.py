"""HDFS adapter: split a Hadoop file system log line into columns.

Example line:
081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating

HDFS lines carry no label. Labels are per block and come from anomaly_label.csv in the
full download, so each line keeps the block IDs it mentions.
"""

import polars as pl

PATTERN = (
    r"^(?P<date>\d{6}) (?P<time>\d{6}) (?P<pid>\d+) (?P<level>\S+) "
    r"(?P<component>[^\s:]+): (?P<message>.*)$"
)


def parse(lines: pl.LazyFrame) -> pl.LazyFrame:
    return (
        lines.with_columns(pl.col("raw").str.extract_groups(PATTERN).alias("p"))
        .unnest("p")
        .with_columns(
            parsed=pl.col("date").is_not_null(),
            timestamp=(pl.col("date") + pl.col("time")).str.strptime(
                pl.Datetime("us"), "%y%m%d%H%M%S", strict=False
            ),
            block_ids=pl.col("raw").str.extract_all(r"blk_-?\d+").list.unique(),
        )
        .select(
            "line_no",
            "parsed",
            "timestamp",
            "pid",
            "level",
            "component",
            "message",
            "block_ids",
            "raw",
        )
    )
