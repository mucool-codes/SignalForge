"""BGL alert episodes. One incident writes thousands of alert lines within seconds, so
alerts are grouped: a new episode starts after `gap_minutes` with no alert."""

from pathlib import Path

import duckdb
import polars as pl


def split_of(ts: pl.Expr, train_end: str, validation_end: str) -> pl.Expr:
    return (
        pl.when(ts < pl.lit(train_end).str.to_datetime())
        .then(pl.lit("train"))
        .when(ts < pl.lit(validation_end).str.to_datetime())
        .then(pl.lit("validation"))
        .otherwise(pl.lit("test"))
    )


def build_episodes(silver_lines: Path, gap_minutes: int, train_end: str, validation_end: str):
    con = duckdb.connect()
    ep = con.sql(
        f"""
        with a as (
          select timestamp as t, node, label from read_parquet('{silver_lines}') where is_alert
        ),
        g as (
          select *, coalesce(epoch(t - lag(t) over (order by t)) > {gap_minutes * 60}, true)
                    ::int as new_ep
          from a
        ),
        n as (select *, sum(new_ep) over (order by t) as episode from g)
        select episode, min(t) as start, max(t) as "end", count(*) as alert_lines,
               arg_min(node, t) as first_node, arg_min(label, t) as first_type,
               count(distinct node) as nodes
        from n group by episode order by episode
        """
    ).pl()
    return ep.with_columns(split=split_of(pl.col("start"), train_end, validation_end))
