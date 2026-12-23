"""Score normal (non-alert) templates as early warnings of BGL alert episodes.

For every template, a "firing" is a run of its lines with less than `gap` minutes between
them (so one burst counts once). Only firings outside an active episode count: lines
written during an incident are part of it, not warnings of it.

    precision  share of firings followed by a new episode in (min_lead, lookback] minutes
    recall     share of episodes with a firing in their warning zone [start - lookback,
               start - min_lead)
    lift       precision divided by the base rate: how much more likely an episode is
               after this template than at a random quiet minute
    lead time  median minutes from the template's first warning-zone line to the episode
"""

from pathlib import Path

import duckdb
import polars as pl


def score_templates(
    silver_lines: Path,
    episodes: pl.DataFrame,
    period: tuple[str, str],
    lookback: int,
    min_lead: int,
    gap: int,
) -> tuple[pl.DataFrame, float]:
    con = duckdb.connect()
    start, end = period
    ep = episodes.filter(
        (pl.col("start") >= pl.lit(start).str.to_datetime())
        & (pl.col("start") < pl.lit(end).str.to_datetime())
    )
    con.register("ep", ep.to_arrow())
    con.execute(
        f"""
        create temp table quiet as
        select l.template_id, l.timestamp as t
        from read_parquet('{silver_lines}') l
        asof left join ep on l.timestamp >= ep.start
        where not l.is_alert
          and l.timestamp >= '{start}' and l.timestamp < '{end}'
          and (ep.start is null or l.timestamp > ep."end" + interval {gap} minute)
        """
    )
    con.execute(
        f"""
        create temp table firings as
        with g as (
          select template_id, t,
                 coalesce(epoch(t - lag(t) over (partition by template_id order by t))
                          > {gap * 60}, true)::int as new_f
          from quiet
        )
        select template_id, t from g where new_f = 1
        """
    )
    precision = con.sql(
        f"""
        select f.template_id, count(*) as firings,
               avg((ep.start is not null
                    and ep.start <= f.t + interval {lookback} minute)::int) as precision
        from firings f
        asof left join ep on f.t + interval {min_lead} minute <= ep.start
        group by 1
        """
    ).pl()
    recall = con.sql(
        f"""
        select q.template_id, count(distinct ep.episode) as episodes_warned,
               median(epoch(ep.start - q.first_t) / 60) as median_lead_min
        from ep join (
          select ep.episode, quiet.template_id, min(quiet.t) as first_t
          from ep join quiet
            on quiet.t >= ep.start - interval {lookback} minute
           and quiet.t < ep.start - interval {min_lead} minute
          group by 1, 2
        ) q on q.episode = ep.episode
        group by 1
        """
    ).pl()
    # Base rate: share of quiet minutes that have a new episode (min_lead, lookback] ahead.
    base = con.execute(
        f"""
        with m as (
          select distinct date_trunc('minute', t) as minute from quiet
        )
        select avg((ep.start is not null
                    and ep.start <= m.minute + interval {lookback} minute)::int)
        from m asof left join ep on m.minute + interval {min_lead} minute <= ep.start
        """
    ).fetchone()[0]
    n_eps = ep.height
    out = (
        precision.join(recall, on="template_id", how="left")
        .with_columns(
            pl.col("episodes_warned").fill_null(0),
            recall=pl.col("episodes_warned").fill_null(0) / n_eps,
            lift=pl.col("precision") / base,
        )
        .sort("lift", descending=True)
    )
    return out, base


def coverage(
    silver_lines: Path,
    episodes: pl.DataFrame,
    period: tuple[str, str],
    template_ids: list[int],
    lookback: int,
    min_lead: int,
    gap: int,
) -> dict[str, float]:
    """How many episodes in the period had at least one catalogue template in their
    warning zone, and how often the catalogue fires with no episode following."""
    con = duckdb.connect()
    start, end = period
    ep = episodes.filter(
        (pl.col("start") >= pl.lit(start).str.to_datetime())
        & (pl.col("start") < pl.lit(end).str.to_datetime())
    )
    con.register("ep", ep.to_arrow())
    ids = ",".join(str(i) for i in template_ids) or "-1"
    con.execute(
        f"""
        create temp table quiet as
        select l.template_id, l.timestamp as t
        from read_parquet('{silver_lines}') l
        asof left join ep on l.timestamp >= ep.start
        where not l.is_alert and l.template_id in ({ids})
          and l.timestamp >= '{start}' and l.timestamp < '{end}'
          and (ep.start is null or l.timestamp > ep."end" + interval {gap} minute)
        """
    )
    warned = con.execute(
        f"""
        select count(distinct ep.episode) from ep join quiet
          on quiet.t >= ep.start - interval {lookback} minute
         and quiet.t < ep.start - interval {min_lead} minute
        """
    ).fetchone()[0]
    firings = con.execute(
        f"""
        with g as (
          select t, coalesce(epoch(t - lag(t) over (order by t)) > {gap * 60}, true)::int
                 as new_f from quiet
        ), f as (select t from g where new_f = 1)
        select count(*), avg((ep.start is not null
                              and ep.start <= f.t + interval {lookback} minute)::int)
        from f asof left join ep on f.t + interval {min_lead} minute <= ep.start
        """
    ).fetchone()
    days = (pl.lit(end).str.to_datetime() - pl.lit(start).str.to_datetime()).dt.total_days()
    n_days = pl.select(days).item()
    return {
        "episodes": ep.height,
        "episodes_warned": warned,
        "coverage": warned / ep.height if ep.height else 0.0,
        "warnings": firings[0],
        "warning_precision": firings[1] or 0.0,
        "false_warnings_per_day": firings[0] * (1 - (firings[1] or 0.0)) / n_days,
    }
