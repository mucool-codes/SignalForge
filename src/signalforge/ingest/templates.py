"""Silver layer: turn log messages into templates with Drain3.

A template is a message with its changing parts replaced by <*>, for example
"generating core.<*>". Millions of lines collapse into a few hundred templates, which is
what makes counting, correlation and modelling possible.

Speed trick: variables such as numbers and block IDs are masked first, so many lines become
identical. Drain3 then only sees each distinct masked message once, and the result is joined
back to every line.
"""

from pathlib import Path

import polars as pl
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

# Masks run in order. Each turns one kind of variable into <*>.
MASKS: dict[str, list[tuple[str, str]]] = {
    "bgl": [
        (r"0x[0-9a-fA-F]+", "<*>"),
        (r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "<*>"),
        (r"\b[0-9a-fA-F]{8,}\b", "<*>"),
        (r"-?\b\d+\b", "<*>"),
    ],
    "hdfs": [
        (r"blk_-?\d+", "blk_<*>"),
        (r"/?\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?", "<*>"),
        (r"-?\b\d+\b", "<*>"),
    ],
}


def mask(messages: pl.Expr, dataset: str) -> pl.Expr:
    for pattern, repl in MASKS[dataset]:
        messages = messages.str.replace_all(pattern, repl)
    return messages.str.strip_chars()


def mine_templates(masked: list[str], sim_th: float, depth: int) -> tuple[list[int], dict]:
    """Feed messages to Drain3 in order. Returns each message's template id and the final
    template text per id (templates can change as more messages arrive)."""
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = depth
    cfg.profiling_enabled = False
    miner = TemplateMiner(config=cfg)
    ids = [miner.add_log_message(m)["cluster_id"] for m in masked]
    templates = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
    return ids, templates


def build_silver(
    dataset: str, bronze_path: Path, out_dir: Path, tag: str, sim_th: float, depth: int
) -> dict[str, Path]:
    """Write <dataset>_<tag>.parquet (every line + template_id) and
    <dataset>_<tag>_templates.parquet (one row per template)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bronze = pl.scan_parquet(bronze_path).with_columns(
        masked=mask(pl.col("message").fill_null(""), dataset)
    )

    distinct = (
        bronze.group_by("masked")
        .agg(first_line=pl.col("line_no").min(), lines=pl.len())
        .sort("first_line")
        .collect()
    )
    ids, templates = mine_templates(distinct["masked"].to_list(), sim_th, depth)
    lookup = distinct.select("masked", "lines").with_columns(template_id=pl.Series(ids))

    tmpl = (
        lookup.group_by("template_id")
        .agg(lines=pl.col("lines").sum(), variants=pl.len())
        .with_columns(template=pl.col("template_id").replace_strict(templates))
        .sort("lines", descending=True)
    )

    lines_out = out_dir / f"{dataset}_{tag}.parquet"
    tmpl_out = out_dir / f"{dataset}_{tag}_templates.parquet"
    bronze.join(lookup.lazy().select("masked", "template_id"), on="masked", how="left").drop(
        "masked"
    ).sink_parquet(lines_out)
    tmpl.write_parquet(tmpl_out)
    return {"lines": lines_out, "templates": tmpl_out}
