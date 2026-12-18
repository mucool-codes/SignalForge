"""HDFS labels are per block, not per line. This builds one row per block with its label.

A line can mention more than one block (a replication names source and target), so each
line is counted once for every block it mentions.
"""

from pathlib import Path

import duckdb


def build_blocks(silver_lines: Path, label_csv: Path, out: Path) -> dict[str, int]:
    con = duckdb.connect()
    con.execute(
        f"""
        copy (
          with l as (
            select unnest(block_ids) as block_id, timestamp, template_id
            from read_parquet('{silver_lines}')
          ),
          b as (
            select block_id, count(*) as n_lines, count(distinct template_id) as n_templates,
                   min(timestamp) as first_ts, max(timestamp) as last_ts
            from l group by block_id
          )
          select b.*, lab.Label = 'Anomaly' as is_anomaly,
                 epoch(b.last_ts - b.first_ts) / 60 as duration_min
          from b left join read_csv('{label_csv}') lab on b.block_id = lab.BlockId
        ) to '{out}' (format parquet)
        """
    )
    q = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    src = f"read_parquet('{out}')"
    return {
        "blocks": q(f"select count(*) from {src}"),
        "anomalous_blocks": q(f"select count(*) from {src} where is_anomaly"),
        "unlabelled_blocks": q(f"select count(*) from {src} where is_anomaly is null"),
    }
