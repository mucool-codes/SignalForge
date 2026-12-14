"""Read a log file as one text column, lazily, so big files never sit in memory."""

from pathlib import Path

import polars as pl


def scan_lines(path: Path) -> pl.LazyFrame:
    """One row per log line: line_no (starting at 1) and raw text."""
    return pl.scan_csv(
        path,
        has_header=False,
        separator="\x1f",  # a control character that never appears in these logs
        quote_char=None,
        schema={"raw": pl.String},
        encoding="utf8-lossy",
    ).with_row_index("line_no", offset=1)
