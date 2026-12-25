"""Test the team on moments with a known answer: half real incidents, half quiet times.

Prompts and the baseline's threshold are chosen on validation months ("dev"). The test months
are for the final comparison."""

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import duckdb
import polars as pl

from signalforge.agents.runner import Team
from signalforge.agents.tools import type_of


def pick_cases(team: Team, split: str, seed: int, round_: int = 1) -> pl.DataFrame:
    """Round 2 draws new cases that no earlier round has used: once a mistake has been read and
    fixed, the old cases can no longer give an honest score."""
    used = [pick_cases(team, split, seed, r)["as_of"] for r in range(1, round_)]
    used = pl.concat(used).implode() if used else []
    seed += round_ - 1
    ev = team.cfg["evaluation"]
    n_inc, n_quiet = (
        (ev["dev_incidents"], ev["dev_quiet"])
        if split == "validation"
        else (ev["incidents"], ev["quiet"])
    )
    into = timedelta(minutes=ev["minutes_into_incident"])
    episodes = pl.read_parquet(team.gold / "bgl_episodes.parquet").filter(pl.col("split") == split)
    kinds = pl.col("first_type").replace_strict(type_of(team.cfg), default="none")
    incidents = (
        episodes.with_columns(true_type=kinds, as_of=pl.col("start") + into)
        .filter(pl.col("true_type") != "none", ~pl.col("as_of").is_in(used))
        .sample(fraction=1, shuffle=True, seed=seed)
        .group_by("true_type", maintain_order=True)
        .head(ev["max_per_type"])
        .sample(fraction=1, shuffle=True, seed=seed)
        .head(n_inc)
        .select("as_of", "true_type", "start")
    )
    lo, hi = episodes["start"].min(), episodes["start"].max()
    quiet = pl.read_parquet(team.gold / "bgl_windows_60.parquet").filter(
        (pl.col("t") > lo)
        & (pl.col("t") < hi)
        & (pl.col("min_since_alert") > team.cfg["window_minutes"] + 5)
        & (pl.col("target_minutes_to_next") > 30)
        & ~pl.col("t").is_in(used)
    )
    noisy = (pl.col("fatal_recent") + pl.col("error_recent")) > 0
    # Half of the quiet cases contain error lines: these are the ones that tempt a false alarm.
    half = n_quiet // 2
    calm = quiet.filter(~noisy).sample(half, seed=seed)
    loud = quiet.filter(noisy).sample(n_quiet - half, seed=seed)
    quiet = pl.concat([calm, loud]).select(
        pl.col("t").alias("as_of"),
        pl.lit("none").alias("true_type"),
        pl.lit(None).cast(pl.Datetime("us")).alias("start"),
    )
    cases = pl.concat([incidents, quiet]).with_row_index("case")
    racks = [
        _true_racks(team, r["start"], r["as_of"]) if r["start"] else []
        for r in cases.iter_rows(named=True)
    ]
    return cases.with_columns(true_racks=pl.Series(racks, dtype=pl.List(pl.String)))


def _true_racks(team: Team, start, as_of) -> list[str]:
    rows = (
        duckdb.connect()
        .execute(
            f"""select distinct split_part(node, '-', 1) from
                read_parquet('{team.silver / "bgl_full.parquet"}')
                where is_alert and node like 'R__%'
                  and timestamp >= '{start}' and timestamp < '{as_of}'"""
        )
        .fetchall()
    )
    return sorted(r[0] for r in rows)


def run_cases(team: Team, cases: pl.DataFrame) -> pl.DataFrame:
    def one(c: dict) -> dict:
        began = time.time()
        s = team.investigate(c["as_of"])
        r = s.report
        print(c["case"], c["true_type"], "->", r.incident_type, r.racks, s.llm_calls, flush=True)
        return {
            **c,
            "verdict": r.verdict,
            "type": r.incident_type,
            "racks": r.racks,
            "verdict_right": (r.verdict == "incident") == (c["true_type"] != "none"),
            "type_right": r.incident_type == c["true_type"],
            "rack_right": (r.racks[0] in c["true_racks"] if r.racks else False)
            if c["true_racks"]
            else None,
            "draft_problems": s.first_draft_problems,
            "removed_claims": s.removed_claims,
            "confidence": r.confidence,
            "summary": r.summary,
            "claims": [f"{x.text} [{', '.join(x.evidence)}]" for x in r.claims],
            "agents": s.done,
            "llm_calls": s.llm_calls,
            "tokens": s.tokens,
            "seconds": time.time() - began,
        }

    with ThreadPoolExecutor(team.cfg["evaluation"]["parallel"]) as pool:
        out = list(pool.map(one, cases.iter_rows(named=True)))
    return pl.DataFrame(out, infer_schema_length=None)


def summarise(res: pl.DataFrame) -> dict[str, float]:
    inc, quiet = (
        res.filter(pl.col("true_type") != "none"),
        res.filter(pl.col("true_type") == "none"),
    )
    return {
        "incidents": inc.height,
        "incidents_found": int(inc["verdict_right"].sum()),
        "type_right": int(inc["type_right"].sum()),
        "rack_right": int(inc["rack_right"].drop_nulls().sum()),
        "rack_cases": inc["rack_right"].drop_nulls().len(),
        "quiet": quiet.height,
        "false_alarms": quiet.height - int(quiet["verdict_right"].sum()),
        "first_drafts_refused": int((res["draft_problems"].list.len() > 0).sum()),
        "claims_removed": int(res["removed_claims"].sum()),
        "llm_calls": int(res["llm_calls"].sum()),
        "tokens": int(res["tokens"].sum()),
        "median_seconds": float(res["seconds"].median()),
    }
