"""Command line entry point: `signalforge ingest --dataset bgl --size sample`."""

import argparse
import sys

import mlflow
import polars as pl

from signalforge.config import load_settings
from signalforge.ingest.bronze import build_bronze
from signalforge.ingest.download import download, download_truth, sha256
from signalforge.ingest.hdfs_blocks import build_blocks
from signalforge.ingest.lines import scan_lines
from signalforge.ingest.parser_eval import grouping_accuracy
from signalforge.ingest.templates import build_silver
from signalforge.quality import check_bronze
from signalforge.tracking import start_run


def ingest(dataset: str, size: str) -> bool:
    settings = load_settings()
    log_path = download(settings, dataset, "sample" if size == "sample" else "full")
    limit = None
    if size == "slice":  # the first 10% of the full file
        limit = scan_lines(log_path).select(pl.len()).collect().item() // 10
    paths = build_bronze(dataset, log_path, settings.bronze_dir(), tag=size, limit=limit)
    report = check_bronze(
        dataset, paths["good"], paths["failed"], settings.quality.max_parse_failure_rate
    )

    with start_run("phase-0-ingest", f"{dataset}-{size}"):
        mlflow.log_params({"dataset": dataset, "size": size, "raw_sha256": sha256(log_path)})
        mlflow.log_metrics(report.metrics)
        mlflow.set_tag("quality_passed", report.passed)

    print(f"\n{dataset} ({size}) -> {paths['good']}")
    for k, v in report.metrics.items():
        print(f"  {k:<20} {v:,.4f}" if isinstance(v, float) else f"  {k:<20} {v:,}")
    if report.passed:
        print("  quality checks: PASSED")
    else:
        print("  quality checks: FAILED")
        for f in report.failures:
            print(f"    - {f}")
    return report.passed


def templates(dataset: str, size: str) -> None:
    settings = load_settings()
    cfg = settings.templates[dataset]
    bronze = settings.bronze_dir() / f"{dataset}_{size}.parquet"
    paths = build_silver(
        dataset, bronze, settings.silver_dir(), size, sim_th=cfg.sim_th, depth=cfg.depth
    )
    tmpl = pl.read_parquet(paths["templates"])

    # Accuracy against loghub's hand labels. Sample lines are matched to our templates by
    # their raw text, so this also works when the templates were mined on the full file.
    truth = pl.read_csv(download_truth(settings, dataset), infer_schema=False)
    sample = pl.read_parquet(settings.bronze_dir() / f"{dataset}_sample.parquet")
    ours = pl.scan_parquet(paths["lines"]).select("raw", "template_id").unique("raw")
    matched = (
        sample.select("line_no", "raw")
        .lazy()
        .join(ours, on="raw", how="left")
        .collect()
        .sort("line_no")
    )
    ga = grouping_accuracy(matched["template_id"].to_list(), truth["EventId"].to_list())

    with start_run("phase-1-templates", f"{dataset}-{size}"):
        mlflow.log_params({"dataset": dataset, "size": size, **cfg.model_dump()})
        mlflow.log_metrics(
            {
                "templates": tmpl.height,
                "true_templates_in_sample": truth["EventId"].n_unique(),
                "grouping_accuracy": ga,
                "unmatched_sample_lines": matched["template_id"].null_count(),
            }
        )
    print(f"\n{dataset} ({size}) -> {paths['lines']}")
    print(f"  templates found       {tmpl.height:,}")
    print(f"  grouping accuracy     {ga:.3f}  (vs loghub labels on the 2k sample)")
    print(tmpl.head(8))

    if dataset == "hdfs" and size == "full":
        labels = settings.raw_dir("hdfs") / "preprocessed" / "anomaly_label.csv"
        stats = build_blocks(paths["lines"], labels, settings.silver_dir() / "hdfs_blocks.parquet")
        with start_run("phase-1-templates", "hdfs-blocks"):
            mlflow.log_metrics(stats)
        print(f"  blocks {stats['blocks']:,}, anomalous {stats['anomalous_blocks']:,}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="signalforge")
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="download, parse to bronze, run quality checks")
    ing.add_argument("--dataset", choices=["bgl", "hdfs", "all"], default="all")
    ing.add_argument("--size", choices=["sample", "slice", "full"], default="sample")
    tpl = sub.add_parser("templates", help="mine templates with Drain3 (silver layer)")
    tpl.add_argument("--dataset", choices=["bgl", "hdfs", "all"], default="all")
    tpl.add_argument("--size", choices=["sample", "slice", "full"], default="sample")
    args = p.parse_args(argv)

    datasets = ["bgl", "hdfs"] if args.dataset == "all" else [args.dataset]
    if args.cmd == "templates":
        for d in datasets:
            templates(d, args.size)
        return 0
    ok = all([ingest(d, args.size) for d in datasets])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
