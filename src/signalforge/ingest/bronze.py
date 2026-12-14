"""Bronze layer: parsed lines saved as Parquet. Failed lines are saved, never dropped."""

from pathlib import Path

import polars as pl

from signalforge.ingest import bgl, hdfs
from signalforge.ingest.lines import scan_lines

ADAPTERS = {"bgl": bgl.parse, "hdfs": hdfs.parse}


def build_bronze(dataset: str, log_path: Path, out_dir: Path, tag: str) -> dict[str, Path]:
    """Parse a log file and write <dataset>_<tag>.parquet plus <dataset>_<tag>_failed.parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parsed = ADAPTERS[dataset](scan_lines(log_path))

    good = out_dir / f"{dataset}_{tag}.parquet"
    failed = out_dir / f"{dataset}_{tag}_failed.parquet"
    parsed.filter(pl.col("parsed")).drop("parsed").sink_parquet(good)
    parsed.filter(~pl.col("parsed")).select("line_no", "raw").sink_parquet(failed)
    return {"good": good, "failed": failed}
