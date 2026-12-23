"""Warning signals beyond single templates: ordered pairs, rate spikes and node spread.

Every signal is reduced to a list of times when it fired, then scored the same way as a
single template (precision, coverage, lift, false warnings per day), so they compare fairly.
"""

from pathlib import Path

import duckdb
import polars as pl


def _period(ep: pl.DataFrame, period: tuple[str, str]) -> pl.DataFrame:
    start, end = (pl.lit(p).str.to_datetime() for p in period)
    return ep.filter((pl.col("start") >= start) & (pl.col("start") < end))


def quiet_lines(silver_lines: Path, ep: pl.DataFrame, period: tuple[str, str], gap: int):
    """Normal lines in the period that are not part of an active episode."""
    con = duckdb.connect()
    con.register("ep", _period(ep, period).to_arrow())
    start, end = period
    return con.sql(
        f"""
        select l.template_id, l.timestamp as t, l.node
        from read_parquet('{silver_lines}') l asof left join ep on l.timestamp >= ep.start
        where not l.is_alert and l.timestamp >= '{start}' and l.timestamp < '{end}'
          and (ep.start is null or l.timestamp > ep."end" + interval {gap} minute)
        """
    ).pl()


def score_signal(
    times: pl.DataFrame,
    ep: pl.DataFrame,
    period: tuple[str, str],
    lookback: int,
    min_lead: int,
    gap: int,
    base_rate: float,
) -> pl.DataFrame:
    """`times` has columns signal, t. Returns one row per signal."""
    con = duckdb.connect()
    eps = _period(ep, period)
    con.register("ep", eps.to_arrow())
    con.register("times", times.to_arrow())
    out = con.sql(
        f"""
        with g as (
          select signal, t, coalesce(epoch(t - lag(t) over (partition by signal order by t))
                 > {gap * 60}, true)::int as new_f from times
        ), f as (select signal, t from g where new_f = 1),
        p as (
          select f.signal, count(*) as firings,
                 avg((ep.start is not null
                      and ep.start <= f.t + interval {lookback} minute)::int) as precision
          from f asof left join ep on f.t + interval {min_lead} minute <= ep.start
          group by 1
        ),
        r as (
          select times.signal, count(distinct ep.episode) as episodes_warned
          from ep join times on times.t >= ep.start - interval {lookback} minute
                           and times.t < ep.start - interval {min_lead} minute
          group by 1
        )
        select p.*, coalesce(r.episodes_warned, 0) as episodes_warned
        from p left join r using (signal)
        """
    ).pl()
    return out.with_columns(
        recall=pl.col("episodes_warned") / max(eps.height, 1),
        lift=pl.col("precision") / base_rate,
    ).sort("lift", descending=True)


def pair_times(quiet: pl.DataFrame, templates: list[int], within_min: int, gap: int):
    """Ordered pairs "A then B within N minutes". The pair fires at B's time."""
    con = duckdb.connect()
    q = quiet.filter(pl.col("template_id").is_in(templates))
    con.register("q", q.to_arrow())
    return con.sql(
        f"""
        with g as (
          select template_id, t, coalesce(epoch(t - lag(t) over (partition by template_id
                 order by t)) > {gap * 60}, true)::int as new_f from q
        ), f as (select template_id, t from g where new_f = 1)
        select a.template_id || '>' || b.template_id as signal, b.t
        from f a join f b on b.t > a.t and b.t <= a.t + interval {within_min} minute
         and a.template_id <> b.template_id
        """
    ).pl()


def spike_times(quiet: pl.DataFrame, bin_min: int = 5, z: float = 3.0, min_count: int = 3):
    """A template "spikes" when its count in a 5-minute bin is far above its own recent
    level (mean + z standard deviations over the previous 24 hours)."""
    bins = (
        quiet.with_columns(bin=pl.col("t").dt.truncate(f"{bin_min}m"))
        .group_by("template_id", "bin")
        .len()
        .sort("template_id", "bin")
    )
    per_day = 24 * 60 // bin_min
    full = (
        bins.group_by("template_id")
        .agg(pl.col("bin").min().alias("lo"), pl.col("bin").max().alias("hi"))
        .with_columns(bin=pl.datetime_ranges("lo", "hi", f"{bin_min}m"))
        .explode("bin")
        .select("template_id", "bin")
        .join(bins, on=["template_id", "bin"], how="left")
        .with_columns(pl.col("len").fill_null(0))
        .sort("template_id", "bin")
        .with_columns(
            mean=pl.col("len").shift(1).rolling_mean(per_day, min_samples=12).over("template_id"),
            sd=pl.col("len").shift(1).rolling_std(per_day, min_samples=12).over("template_id"),
        )
    )
    spikes = full.filter(
        (pl.col("len") >= min_count) & (pl.col("len") > pl.col("mean") + z * pl.col("sd"))
    )
    return spikes.select(signal=pl.lit("any template spike"), t=pl.col("bin"))


def node_spread(silver_lines: Path, ep: pl.DataFrame, first_minutes: int = 10) -> pl.DataFrame:
    """For each episode: how far did alerts spread in its first minutes? BGL node names
    encode location: rack R30, midplane R30-M0, node card R30-M0-N9."""
    con = duckdb.connect()
    con.register("ep", ep.select("episode", "start", "end").to_arrow())
    return con.sql(
        f"""
        select ep.episode,
               count(distinct l.node) as nodes,
               count(distinct split_part(l.node, '-', 1) || '-' || split_part(l.node, '-', 2))
                 as midplanes,
               count(distinct split_part(l.node, '-', 1)) as racks
        from ep join read_parquet('{silver_lines}') l
          on l.is_alert and l.node is not null
         and l.timestamp >= ep.start and l.timestamp <= ep.start + interval {first_minutes} minute
        group by 1
        """
    ).pl()
