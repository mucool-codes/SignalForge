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


def _models_cfg() -> dict:
    import yaml

    from signalforge.config import ROOT

    return yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())


def detect_hdfs() -> None:
    """Phase 2A: rungs 0 to 2 of the model ladder on HDFS blocks."""
    from signalforge.config import ROOT
    from signalforge.features.hdfs_vectors import build_counts
    from signalforge.models import hdfs_detect as h

    settings, cfg = load_settings(), _models_cfg()
    hc, seed = cfg["hdfs"], cfg["seed"]
    gold = ROOT / settings.data_dir / "gold"
    path = build_counts(
        settings.silver_dir() / "hdfs_full.parquet",
        settings.silver_dir() / "hdfs_blocks.parquet",
        gold / "hdfs_counts.parquet",
        hc["split"],
        seed,
    )
    df = pl.read_parquet(path)
    d = h.load(df)
    rule, unseen = h.rule_scores(d)
    pca, k = h.pca_scores(d, hc["pca_max_components"], seed)
    runs = {
        "rule": (h.evaluate(d, rule, fixed_threshold=1.0), {"unseen_templates": len(unseen)}),
        "pca": (h.evaluate(d, pca), {"components": k}),
        "isolation_forest": (
            h.evaluate(d, h.iforest_scores(d, hc["isolation_forest_trees"], seed)),
            {"trees": hc["isolation_forest_trees"]},
        ),
        "logistic_regression": (h.evaluate(d, h.logreg_scores(d, seed)), {}),
        "random_forest": (
            h.evaluate(d, h.forest_scores(d, hc["random_forest_trees"], seed)[0]),
            {"trees": hc["random_forest_trees"]},
        ),
    }
    purity = h.signature_purity(df.filter(pl.col("split") == "train"))
    rows = []
    for name, (res, params) in runs.items():
        with start_run("phase-2-hdfs-detect", name):
            mlflow.log_params({"seed": seed, **params})
            mlflow.log_metric("threshold", res["threshold"])
            for part in ("validation", "test"):
                mlflow.log_metrics({f"{part}_{k2}": v for k2, v in res[part].items()})
            mlflow.log_metrics(purity)
        rows.append({"model": name, **{k2: res["test"][k2] for k2 in res["test"]}})
    out = pl.DataFrame(rows)
    out.write_parquet(gold / "hdfs_results.parquet")
    print(out)
    print(purity)


def correlate_bgl() -> None:
    """Phase 2B: score early-warning signals on train months, check them on validation."""
    from signalforge.config import ROOT
    from signalforge.correlation import signals as sg
    from signalforge.correlation.episodes import build_episodes
    from signalforge.correlation.precursors import coverage, score_templates

    settings, cfg = load_settings(), _models_cfg()
    b = cfg["bgl"]
    lines = settings.silver_dir() / "bgl_full.parquet"
    gold = ROOT / settings.data_dir / "gold"
    gold.mkdir(parents=True, exist_ok=True)
    L, K, G = b["lookback_minutes"], b["min_lead_minutes"], b["episode_gap_minutes"]
    ep = build_episodes(lines, G, b["train_end"], b["validation_end"])
    ep.write_parquet(gold / "bgl_episodes.parquet")
    train, val = ("2005-06-01", b["train_end"]), (b["train_end"], b["validation_end"])

    tr, base_tr = score_templates(lines, ep, train, L, K, G)
    va, base_va = score_templates(lines, ep, val, L, K, G)
    names = pl.read_parquet(settings.silver_dir() / "bgl_full_templates.parquet").select(
        "template_id", "template"
    )
    cat = (
        tr.filter(pl.col("episodes_warned") >= b["min_episodes"])
        .join(
            va.select(
                "template_id",
                *[pl.col(c).alias(f"val_{c}") for c in ("firings", "precision", "lift")],
                pl.col("episodes_warned").alias("val_episodes_warned"),
            ),
            on="template_id",
            how="left",
        )
        .join(names, on="template_id")
        .with_columns(kept=(pl.col("lift") >= 2) & (pl.col("val_lift").fill_null(0) >= 1.5))
        .sort("lift", descending=True)
    )
    cat.write_parquet(gold / "bgl_precursors.parquet")
    strong = cat.filter(pl.col("lift") >= 2)["template_id"].to_list()
    kept = cat.filter("kept")["template_id"].to_list()

    qt, qv = sg.quiet_lines(lines, ep, train, G), sg.quiet_lines(lines, ep, val, G)
    spikes = {
        "train": sg.score_signal(sg.spike_times(qt), ep, train, L, K, G, base_tr).row(
            0, named=True
        ),
        "validation": sg.score_signal(sg.spike_times(qv), ep, val, L, K, G, base_va).row(
            0, named=True
        ),
    }
    spread = sg.node_spread(lines, ep)
    spread.write_parquet(gold / "bgl_spread.parquet")

    with start_run("phase-2-bgl-correlate", "precursors"):
        mlflow.log_params({k2: v for k2, v in b.items()})
        mlflow.log_metrics({"base_rate_train": base_tr, "base_rate_validation": base_va})
        for label, ids in (("strong_on_train", strong), ("kept_after_validation", kept)):
            for name, per in (("train", train), ("validation", val)):
                cov = coverage(lines, ep, per, ids, L, K, G)
                mlflow.log_metrics({f"{label}_{name}_{k2}": v for k2, v in cov.items()})
                print(label, name, cov)
        for name, row in spikes.items():
            mlflow.log_metrics({f"spikes_{name}_{k2}": row[k2] for k2 in ("precision", "recall")})
            print("spikes", name, row)
    print(ep.group_by("split").len())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="signalforge")
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="download, parse to bronze, run quality checks")
    ing.add_argument("--dataset", choices=["bgl", "hdfs", "all"], default="all")
    ing.add_argument("--size", choices=["sample", "slice", "full"], default="sample")
    tpl = sub.add_parser("templates", help="mine templates with Drain3 (silver layer)")
    tpl.add_argument("--dataset", choices=["bgl", "hdfs", "all"], default="all")
    tpl.add_argument("--size", choices=["sample", "slice", "full"], default="sample")
    sub.add_parser("detect-hdfs", help="Phase 2: HDFS anomaly detection, rungs 0 to 2")
    sub.add_parser("correlate-bgl", help="Phase 2: BGL early-warning signals")
    args = p.parse_args(argv)
    if args.cmd == "detect-hdfs":
        detect_hdfs()
        return 0
    if args.cmd == "correlate-bgl":
        correlate_bgl()
        return 0

    datasets = ["bgl", "hdfs"] if args.dataset == "all" else [args.dataset]
    if args.cmd == "templates":
        for d in datasets:
            templates(d, args.size)
        return 0
    ok = all([ingest(d, args.size) for d in datasets])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
