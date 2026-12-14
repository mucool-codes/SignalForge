"""Data quality checks that run before anything downstream.

Each check returns a number. Hard checks stop the pipeline; soft checks are only reported,
because some oddities (duplicate lines, out-of-order times) are real features of logs.
"""

from dataclasses import dataclass, field
from pathlib import Path

import duckdb


@dataclass
class QualityReport:
    dataset: str
    metrics: dict[str, float] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def check_bronze(
    dataset: str, good: Path, failed: Path, max_parse_failure_rate: float
) -> QualityReport:
    con = duckdb.connect()
    g, f = f"read_parquet('{good}')", f"read_parquet('{failed}')"
    q = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731

    rows = q(f"select count(*) from {g}")
    failed_rows = q(f"select count(*) from {f}")
    total = rows + failed_rows
    r = QualityReport(dataset)
    m = r.metrics
    m["total_lines"] = total
    m["parsed_lines"] = rows
    m["parse_failure_rate"] = failed_rows / total if total else 1.0
    m["missing_timestamps"] = q(f"select count(*) from {g} where timestamp is null")
    m["duplicate_lines"] = rows - q(f"select count(distinct raw) from {g}")
    m["out_of_order_lines"] = q(
        f"select count(*) from (select timestamp < lag(timestamp) over (order by line_no) "
        f"as back from {g}) where back"
    )
    if rows:
        m["span_hours"] = q(f"select epoch(max(timestamp) - min(timestamp)) / 3600 from {g}")
    if dataset == "bgl" and rows:
        m["alert_lines"] = q(f"select count(*) from {g} where is_alert")
        m["alert_rate"] = m["alert_lines"] / rows

    # Hard checks: these stop the pipeline.
    if total == 0:
        r.failures.append("file is empty")
    if m["parse_failure_rate"] > max_parse_failure_rate:
        r.failures.append(
            f"parse failure rate {m['parse_failure_rate']:.2%} is above "
            f"{max_parse_failure_rate:.2%}"
        )
    if m["missing_timestamps"] > 0:
        r.failures.append(f"{m['missing_timestamps']} parsed lines have no timestamp")
    return r
