"""Command line entry point: `signalforge ingest --dataset bgl --size sample`."""

import argparse
import sys

import mlflow

from signalforge.config import load_settings
from signalforge.ingest.bronze import build_bronze
from signalforge.ingest.download import download, sha256
from signalforge.quality import check_bronze
from signalforge.tracking import start_run


def ingest(dataset: str, size: str) -> bool:
    settings = load_settings()
    log_path = download(settings, dataset, size)
    paths = build_bronze(dataset, log_path, settings.bronze_dir(), tag=size)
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="signalforge")
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="download, parse to bronze, run quality checks")
    ing.add_argument("--dataset", choices=["bgl", "hdfs", "all"], default="all")
    ing.add_argument("--size", choices=["sample", "full"], default="sample")
    args = p.parse_args(argv)

    datasets = ["bgl", "hdfs"] if args.dataset == "all" else [args.dataset]
    ok = all([ingest(d, args.size) for d in datasets])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
