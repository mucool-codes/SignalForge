"""BGL adapter: split a Blue Gene/L log line into columns.

Example line:
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected

The first field is the label: "-" means normal, anything else names an alert type.
"""

import polars as pl

PATTERN = (
    r"^(?P<label>\S+) (?P<epoch>\d+) (?P<date>\S+) (?P<node>\S+) (?P<time>\S+) "
    r"(?P<node_repeat>\S+) (?P<type>\S+) (?P<component>\S+) (?P<level>\S+) ?(?P<message>.*)$"
)


def parse(lines: pl.LazyFrame) -> pl.LazyFrame:
    return (
        lines.with_columns(pl.col("raw").str.extract_groups(PATTERN).alias("p"))
        .unnest("p")
        .with_columns(
            parsed=pl.col("epoch").is_not_null(),
            timestamp=pl.col("time").str.strptime(
                pl.Datetime("us"), "%Y-%m-%d-%H.%M.%S%.f", strict=False
            ),
            is_alert=pl.col("label") != "-",
        )
        .select(
            "line_no",
            "parsed",
            "timestamp",
            "label",
            "is_alert",
            "node",
            "type",
            "component",
            "level",
            "message",
            "raw",
        )
    )
