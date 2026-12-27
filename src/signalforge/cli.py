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


def predict_bgl() -> None:
    """Phase 3: window table, then rungs 0 to 3 of the ladder. Prints validation only."""
    import pickle

    from signalforge.config import ROOT
    from signalforge.features import bgl_windows as bw
    from signalforge.models import bgl_predict as bp

    settings, cfg = load_settings(), _models_cfg()
    b, p, seed = cfg["bgl"], cfg["predict"], cfg["seed"]
    lines = settings.silver_dir() / "bgl_full.parquet"
    gold = ROOT / settings.data_dir / "gold"
    episodes = pl.read_parquet(gold / "bgl_episodes.parquet")
    vocabulary = bw.pick_vocabulary(lines, b["train_end"])
    for lb in p["lookback_choices"]:
        bw.build_windows(lines, vocabulary, lb, b["episode_gap_minutes"]).write_parquet(
            gold / f"bgl_windows_{lb}.parquet"
        )
    tasks = {lb: bp.load_task(gold, lb, cfg) for lb in p["lookback_choices"]}

    study = bp.tune_lightgbm(tasks, cfg)
    best = dict(study.best_params)
    task = tasks[best.pop("lookback")]
    best["n_estimators"] = study.best_trial.user_attrs["n_estimators"]
    kept = pl.read_parquet(gold / "bgl_precursors.parquet").filter("kept")["template_id"]
    # The rule uses the same 60-minute memory it had in Phase 2.
    rule_task = tasks[b["lookback_minutes"]]
    models = {
        "logistic_regression": bp.logistic(seed),
        "random_forest": bp.forest(p["random_forest_trees"], seed),
        "lightgbm": bp.lgbm(best, seed),
        "lightgbm_team": bp.lgbm_team(best, seed, p["team_size"]),
    }
    later = ("validation", "test")
    bp.save_scores(
        gold, "rule", rule_task, {s: bp.rule_scores(rule_task, s, kept.to_list()) for s in later}
    )
    for name, m in models.items():
        m.fit(task.x("train"), task.y("train"))
        bp.save_scores(gold, name, task, {s: m.predict_proba(task.x(s))[:, 1] for s in later})
    bundle = {
        "model": models["lightgbm_team"],
        "features": task.features,
        "params": study.best_params,
    }
    (gold / "bgl_lightgbm.pkl").write_bytes(pickle.dumps(bundle))

    table = bp.score_all(gold, task, episodes, "validation", p["false_alarms_per_day"])
    for row in table.iter_rows(named=True):
        with start_run("phase-3-bgl-predict", row["model"]):
            mlflow.log_params({"seed": seed, "vocabulary": len(vocabulary), **p})
            if row["model"].startswith("lightgbm"):
                mlflow.log_params(study.best_params)
                mlflow.log_metric("walk_forward_lift", study.best_value)
            mlflow.log_metrics({f"validation_{k}": v for k, v in row.items() if k != "model"})
    print("best settings", study.best_params, best["n_estimators"], "trees")
    print("PR-AUC / base rate per block", study.best_trial.user_attrs["lifts"])
    print(table)


def deep_bgl(which: str) -> None:
    """Phase 3, rungs 4 and 5: LSTM or LoRA on the same splits as LightGBM."""
    from signalforge.config import ROOT
    from signalforge.features.bgl_sequences import events
    from signalforge.models import bgl_predict as bp

    settings, cfg = load_settings(), _models_cfg()
    gold = ROOT / settings.data_dir / "gold"
    lookback = cfg["bgl"]["lookback_minutes"]
    task = bp.load_task(gold, lookback, cfg)
    ev = events(settings.silver_dir() / "bgl_full.parquet")
    info = {}
    if which == "lstm":
        from signalforge.models import bgl_lstm

        _, scores, history = bgl_lstm.train(
            task, ev, lookback, cfg["lstm"], cfg["bgl"]["train_end"], cfg["seed"]
        )
    else:
        from signalforge.models import bgl_lora

        names = pl.read_parquet(settings.silver_dir() / "bgl_full_templates.parquet")
        names = dict(zip(names["template_id"], names["template"], strict=True))
        model, scores, history, info = bgl_lora.train(
            task, ev, names, lookback, cfg["lora"], cfg["seed"]
        )
        model.save_pretrained(gold / "bgl_lora")
    bp.save_scores(gold, which, task, scores)
    pl.DataFrame(history).write_parquet(gold / f"bgl_{which}_history.parquet")
    with start_run("phase-3-bgl-predict", which):
        mlflow.log_params({"seed": cfg["seed"], **cfg[which], **info})
        for h in history:
            mlflow.log_metrics({k: v for k, v in h.items() if k != "epoch"}, step=h["epoch"])
    print(pl.DataFrame(history), info)
    episodes = pl.read_parquet(gold / "bgl_episodes.parquet")
    print(bp.score_all(gold, task, episodes, "validation", cfg["predict"]["false_alarms_per_day"]))


def repeat_deep(which: str, seeds: list[int]) -> None:
    """Phase 3b: the same LSTM or LoRA training again with other random seeds. Saves the
    scores of each seed and prints nothing about the test months."""
    from signalforge.config import ROOT
    from signalforge.features.bgl_sequences import events
    from signalforge.models import bgl_predict as bp

    settings, cfg = load_settings(), _models_cfg()
    gold = ROOT / settings.data_dir / "gold"
    lookback = cfg["bgl"]["lookback_minutes"]
    task = bp.load_task(gold, lookback, cfg)
    ev = events(settings.silver_dir() / "bgl_full.parquet")
    names = pl.read_parquet(settings.silver_dir() / "bgl_full_templates.parquet")
    names = dict(zip(names["template_id"], names["template"], strict=True))
    for seed in seeds:
        if (gold / "bgl_seeds" / f"{which}_{seed}.parquet").exists():
            print(which, seed, "already done")
            continue
        if which == "lstm":
            from signalforge.models import bgl_lstm

            _, scores, history = bgl_lstm.train(
                task, ev, lookback, cfg["lstm"], cfg["bgl"]["train_end"], seed
            )
        else:
            from signalforge.models import bgl_lora

            _, scores, history, _ = bgl_lora.train(task, ev, names, lookback, cfg["lora"], seed)
        bp.save_scores(gold, f"{which}_{seed}", task, scores, folder="bgl_seeds")
        with start_run("phase-3b-seeds", f"{which}_{seed}"):
            mlflow.log_params({"seed": seed, "model": which, **cfg[which]})
            for h in history:
                mlflow.log_metrics({k: v for k, v in h.items() if k != "epoch"}, step=h["epoch"])
        best = max(h["val_pr_auc"] for h in history)
        print(which, seed, f"epochs {len(history)}, best validation PR-AUC {best:.3f}", flush=True)


def alarm_margin() -> None:
    """Phase 3b: replay the earlier months to see how strict an alarm limit must be."""
    import pickle

    from signalforge.config import ROOT
    from signalforge.models import alarm_margin as am
    from signalforge.models import bgl_predict as bp

    settings, cfg = load_settings(), _models_cfg()
    gold, c, seed = ROOT / settings.data_dir / "gold", cfg["alarm_margin"], cfg["seed"]
    task = bp.load_task(gold, cfg["bgl"]["lookback_minutes"], cfg)
    bundle = pickle.loads((gold / "bgl_lightgbm.pkl").read_bytes())
    best = {k: v for k, v in bundle["params"].items() if k != "lookback"}
    best["n_estimators"] = bundle["model"].estimators_[0].n_estimators
    models = {
        "logistic_regression": lambda: bp.logistic(seed),
        "random_forest": lambda: bp.forest(cfg["predict"]["random_forest_trees"], seed),
        "lightgbm_team": lambda: bp.lgbm_team(best, seed, cfg["predict"]["team_size"]),
    }
    r = am.replay(
        task,
        pl.read_parquet(gold / "bgl_episodes.parquet"),
        models,
        c["first_period"],
        cfg["bgl"]["validation_end"],
        c["targets"],
    )
    target, table = am.choose(r, cfg["predict"]["false_alarms_per_day"], c["share_within_budget"])
    r.write_parquet(gold / "bgl_alarm_margin.parquet")
    with start_run("phase-3b-alarm-margin", "replay"):
        mlflow.log_params({k: v for k, v in c.items() if k != "targets"})
        for row in table.iter_rows(named=True):
            mlflow.log_metrics(
                {k: v for k, v in row.items() if k != "target"}, int(row["target"] * 100)
            )
        mlflow.log_metric("chosen_target", target or 0)
    print(table)
    print("loosest target that keeps the budget:", target)


def watch_chips(split: str) -> None:
    """Phase 3b: which chip fails next? Walk-forward on the earlier months, or the test
    months once."""
    from signalforge.config import ROOT
    from signalforge.features import bgl_chips as bc
    from signalforge.models import chip_watch as cw

    settings, cfg = load_settings(), _models_cfg()
    gold, c, b, seed = ROOT / settings.data_dir / "gold", cfg["chips"], cfg["bgl"], cfg["seed"]
    out = gold / f"bgl_chip_ranks_{split}.parquet"
    if split == "test" and out.exists():
        print(f"The test months were already scored. Delete {out} to score them again.")
        print(cw.summary(pl.read_parquet(out)))
        return
    episodes = pl.read_parquet(gold / "bgl_episodes.parquet")
    if split == "validation":
        episodes = episodes.filter(pl.col("split") != "test")
    log = bc.load(
        settings.silver_dir() / "bgl_full.parquet",
        episodes,
        b["train_end"],
        c["first_minutes"],
        b["min_lead_minutes"],
        c["min_chips"],
    )
    f = bc.ChipFeatures(log)
    if split == "validation":
        blocks = [(log.index(lo), log.index(hi)) for lo, hi in c["blocks"]]
    else:
        blocks = [(log.index(b["validation_end"]), log.days)]
    parts = []
    for lo, hi in blocks:
        x, y, w = cw.training_rows(
            f, range(c["first_train_day"], lo), c["target"], c["negatives"], seed
        )
        scorers = cw.baselines(f)
        for name in ("logistic_regression", "lightgbm"):
            fitted = cw.fit(name, x, y, w, seed)
            scorers[name] = lambda x, m=fitted: cw.predict(m, x)
        parts.append(cw.ranks(f, range(lo, hi), scorers, seed).with_columns(block=pl.lit(lo)))
    r = pl.concat(parts)
    r.write_parquet(out)
    table = cw.summary(r)
    for name in table["model"].unique():
        with start_run("phase-3b-chips", f"{split}_{name}"):
            mlflow.log_params({"seed": seed, **{k: v for k, v in c.items() if k != "blocks"}})
            for row in table.filter(pl.col("model") == name).iter_rows(named=True):
                kind = row["kind"].replace(",", "").replace(" ", "_")
                mlflow.log_metrics(
                    {f"{kind}_{k}": v for k, v in row.items() if k not in ("kind", "model")}
                )
    with pl.Config(tbl_rows=50):
        print(table)


def second_look() -> None:
    """Phase 3b: score every seed and the stricter limits on the test months, once."""
    from signalforge.config import ROOT
    from signalforge.models import bgl_predict as bp
    from signalforge.models import second_look as sl

    settings, cfg = load_settings(), _models_cfg()
    gold = ROOT / settings.data_dir / "gold"
    out = gold / "bgl_second_look.parquet"
    if out.exists():
        table = pl.read_parquet(out)
        print(f"The second look was already taken. Delete {out} to repeat it.")
    else:
        done = len(list((gold / "bgl_seeds").glob("*.parquet")))
        if done < 2 * cfg["repeat"]["seeds"]:
            raise SystemExit(f"Only {done} seed runs are saved. Finish `repeat-deep` first.")
        task = bp.load_task(gold, cfg["bgl"]["lookback_minutes"], cfg)
        episodes = pl.read_parquet(gold / "bgl_episodes.parquet")
        targets = [cfg["predict"]["false_alarms_per_day"], cfg["alarm_margin"]["chosen_target"]]
        table = sl.score(gold, task, episodes, targets)
        table.write_parquet(out)
        for row in table.iter_rows(named=True):
            with start_run("phase-3b-second-look", f"{row['model']}_{row['target']}"):
                mlflow.log_metrics({k: v for k, v in row.items() if k not in ("model", "family")})
    with pl.Config(tbl_rows=80, tbl_cols=20):
        print(table)
        print(sl.seed_summary(table))


def score_test_bgl() -> None:
    """Phase 3, last step: unlock the test months, once, for every saved model."""
    import pickle

    from signalforge.config import ROOT
    from signalforge.models import bgl_predict as bp

    settings, cfg = load_settings(), _models_cfg()
    gold = ROOT / settings.data_dir / "gold"
    out = gold / "bgl_test_results.parquet"
    if out.exists():
        print(f"The test months were already scored. Delete {out} to score them again.")
        print(pl.read_parquet(out))
        return
    bundle = pickle.loads((gold / "bgl_lightgbm.pkl").read_bytes())
    task = bp.load_task(gold, bundle["params"]["lookback"], cfg)
    episodes = pl.read_parquet(gold / "bgl_episodes.parquet")
    table = bp.score_all(gold, task, episodes, "test", cfg["predict"]["false_alarms_per_day"])
    spread = pl.read_parquet(gold / "bgl_spread.parquet").select("episode", "racks")
    groups = bp.caught_by_group(gold, task, episodes, spread, "test", table)
    table.write_parquet(out)
    groups.write_parquet(gold / "bgl_test_groups.parquet")
    for row in table.iter_rows(named=True):
        with start_run("phase-3-bgl-test", row["model"]):
            mlflow.log_metrics({f"test_{k}": v for k, v in row.items() if k != "model"})
            if row["model"] == cfg["predict"]["final_model"]:
                mlflow.log_params(bundle["params"])
                mlflow.log_artifact(gold / "bgl_lightgbm.pkl")
    print(table)
    print(groups)


def investigate(at: str, use_llm: bool) -> None:
    """Phase 4: the agents look at one moment. An incident waits for `signalforge approve`."""
    from datetime import datetime

    from signalforge.agents.runner import Team, show

    as_of = datetime.fromisoformat(at)
    run_id = f"{as_of:%Y%m%d-%H%M%S}-{datetime.now():%H%M%S}"
    state = Team(use_llm).investigate(as_of, run_id)
    print(show(state))
    if state.triage.level != "quiet":
        print(f"\nWaiting for you: signalforge approve --run {run_id} --decision yes|no")


def monitor(charts: bool) -> None:
    """Phase 5: weekly drift, and one model left alone against models retrained monthly."""
    import pickle
    from datetime import datetime

    import numpy as np

    from signalforge.config import ROOT
    from signalforge.features import bgl_windows as bw
    from signalforge.models import bgl_predict as bp
    from signalforge.monitor import drift, report, retrain

    settings, cfg = load_settings(), _models_cfg()
    b, p, c, seed = cfg["bgl"], cfg["predict"], cfg["monitor"], cfg["seed"]
    lines, gold = settings.silver_dir() / "bgl_full.parquet", ROOT / settings.data_dir / "gold"
    episodes = pl.read_parquet(gold / "bgl_episodes.parquet")
    train_end = datetime.fromisoformat(b["train_end"])
    val_end = datetime.fromisoformat(b["validation_end"])

    # The same quiet steps every month, with the messages known by then as inputs.
    tables = {}
    for month in c["months"]:
        w = bw.build_windows(
            lines, bw.pick_vocabulary(lines, month), b["lookback_minutes"], b["episode_gap_minutes"]
        )
        first = w["t"].min() + pl.duration(days=1)
        tables[datetime.fromisoformat(month)] = w.filter(pl.col("quiet"), pl.col("t") >= first)
    steps = tables[train_end]
    first, end = steps["t"].min().replace(hour=0, minute=0), steps["t"].max()
    later = drift.weeks(train_end, val_end) + drift.weeks(val_end, end)
    changes = drift.weekly_drift(steps, train_end, later)
    numbers, limit = drift.verdicts(changes)
    messages = drift.unseen_messages(lines, drift.weeks(first, train_end), later)

    bundle = pickle.loads((gold / "bgl_lightgbm.pkl").read_bytes())
    best = {k: v for k, v in bundle["params"].items() if k != "lookback"}
    best["n_estimators"] = bundle["model"].estimators_[0].n_estimators
    models = {("logistic_regression", seed): lambda: bp.logistic(seed)}
    for i in range(c["seeds"]):
        s = seed + 100 * i
        models["lightgbm_team", s] = lambda s=s: bp.lgbm_team(best, s, p["team_size"])
    results, extra = retrain.compare(
        tables,
        bw.feature_names,
        episodes,
        models,
        end,
        cfg["alarm_margin"]["chosen_target"],
        c["recent_days"],
        b["min_lead_minutes"],
        p["horizon_minutes"],
    )
    scorer, whole = extra["scorer"], extra["steps"]
    kept = pl.read_parquet(gold / "bgl_precursors.parquet").filter("kept")["template_id"]
    fired = whole.select(pl.max_horizontal(f"tpl_{t}" for t in kept) > 0).to_series()
    rule = scorer.at(fired.to_numpy().astype(float), 1.0)
    rng = np.random.default_rng(seed)
    counts = {
        rule["alarms"],
        *(round(v) for v in results.group_by("model", "plan").agg(pl.median("alarms"))["alarms"]),
    }
    luck = {n: float(np.mean([scorer.random_caught(n, rng) for _ in range(50)])) for n in counts}

    data = report.health(numbers, messages, limit, results, rule, luck)
    report.save(data, gold / "health.json")
    if charts:
        report.charts(data, ROOT / "docs" / "reports" / "phase-5")
    results.drop("limits").write_parquet(gold / "bgl_retraining.parquet")
    for row in data["retraining"]["plans"]:
        with start_run("phase-5-retraining", f"{row['model']}, {row['plan']}"):
            mlflow.log_params({**c, "model": row["model"], "plan": row["plan"]})
            mlflow.log_metrics({k: v for k, v in row.items() if k not in ("model", "plan")})
    with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=200):
        print(pl.DataFrame(data["weeks"]))
        print(pl.DataFrame(data["retraining"]["plans"]))
        print("rule", data["retraining"]["rule"])


def prepare() -> None:
    """Phase 5: build whatever the dashboard still needs, in order. Skips what exists."""
    from signalforge.config import ROOT

    settings = load_settings()
    bronze, silver = settings.bronze_dir(), settings.silver_dir()
    gold = ROOT / settings.data_dir / "gold"
    steps = [
        # The message templates are checked against loghub's hand-labelled sample.
        (bronze / "bgl_sample.parquet", "Downloading the labelled sample",
         ["ingest", "--dataset", "bgl", "--size", "sample"]),
        (bronze / "bgl_full.parquet", "Downloading and reading the BGL log",
         ["ingest", "--dataset", "bgl", "--size", "full"]),
        (silver / "bgl_full_templates.parquet", "Finding message templates",
         ["templates", "--dataset", "bgl", "--size", "full"]),
        (gold / "bgl_precursors.parquet", "Finding incidents and early warnings",
         ["correlate-bgl"]),
        (gold / "bgl_lightgbm.pkl", "Training the forecast models", ["predict-bgl"]),
        (gold / "health.json", "Checking for drift, and comparing retrained models",
         ["monitor"]),
    ]  # fmt: skip
    for i, (made, what, command) in enumerate(steps, 1):
        # The mark stays behind if a step is stopped halfway, so it runs again next time.
        mark = made.with_name(made.name + ".unfinished")
        if made.exists() and not mark.exists():
            continue
        print(f"[{i}/{len(steps)}] {what}...", flush=True)
        made.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
        if main(command):
            raise SystemExit(f"This step failed: signalforge {' '.join(command)}")
        mark.unlink()
    print("The data is ready.", flush=True)


def make_replay(use_gemini: bool | None = None):
    import yaml

    from signalforge.config import ROOT
    from signalforge.serve.replay import Replay
    from signalforge.serve.reports import Reports
    from signalforge.serve.source import load_checkpoints

    settings = load_settings()
    cfg = yaml.safe_load((ROOT / "configs" / "serve.yaml").read_text())
    if use_gemini is not None:
        cfg["reports"]["use_gemini"] = use_gemini
    data = ROOT / settings.data_dir
    saved = load_checkpoints(settings.silver_dir(), data / "gold", _models_cfg())
    return Replay(saved, cfg, lambda cb: Reports(data, data / "gold", cfg["reports"], cb))


def _in_use(port: int) -> bool:
    import socket

    try:
        socket.create_connection(("localhost", port), timeout=1).close()
        return True
    except OSError:
        return False


def _is_signalforge(port: int) -> bool:
    import json
    from urllib.request import urlopen

    try:
        with urlopen(f"http://localhost:{port}/api/summary", timeout=2) as r:
            return "racks" in json.load(r)
    except (OSError, ValueError, TypeError):
        return False


def serve(host: str | None, port: int | None, no_llm: bool, open_page: bool) -> None:
    """Phase 5: the live dashboard, on this computer only."""
    import threading
    import webbrowser

    import uvicorn
    import yaml

    from signalforge.config import ROOT
    from signalforge.serve.app import create_app

    cfg = yaml.safe_load((ROOT / "configs" / "serve.yaml").read_text())
    host, wanted = host or cfg["host"], port or cfg["port"]
    if _in_use(wanted) and _is_signalforge(wanted):
        print(f"SignalForge is already running at http://localhost:{wanted}")
        if open_page:
            webbrowser.open(f"http://localhost:{wanted}")
        return
    # Another program may own the usual port. Move on, unless this port was asked for.
    free = [p for p in range(wanted, wanted + (1 if port else 20)) if not _in_use(p)]
    if not free:
        raise SystemExit(f"Port {wanted} is used by another program. Choose one with --port.")
    port = free[0]
    page = f"http://localhost:{port}"

    replay = make_replay(use_gemini=False if no_llm else None)
    replay.start()
    print(f"Open {page} in your browser. Press Ctrl+C here to stop.", flush=True)
    if open_page:  # a moment later, when the service is listening
        threading.Timer(1.5, webbrowser.open, [page]).start()
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(replay),
            host=host,
            port=port,
            log_level="warning",
            timeout_graceful_shutdown=2,
        )
    )
    stop = server.handle_exit

    def end_streams_then_stop(sig, frame):
        replay.close()  # open pages hold a connection that would otherwise never finish
        stop(sig, frame)

    server.handle_exit = end_streams_then_stop
    try:
        server.run()
    except KeyboardInterrupt:  # Ctrl+C is the normal way to stop
        pass


def evaluate_agents(split: str, round_: int, fixes: str | None) -> None:
    """Phase 4: Gemini team against the no-LLM baseline on the same known cases."""
    from signalforge.agents.evaluate import pick_cases, run_cases, summarise
    from signalforge.agents.runner import Team

    seed = _models_cfg()["seed"]
    rows = []
    tag = "" if fixes is None else "_" + (fixes.replace(",", "+") or "none")
    for name, use_llm in (("no_llm", False), (f"gemini{tag}", True)):
        team = Team(use_llm)
        if fixes is not None:
            team.cfg["fixes"] = {k: k in fixes.split(",") for k in team.cfg["fixes"]}
        res = run_cases(team, pick_cases(team, split, seed, round_))
        res.write_parquet(team.gold / f"agent_eval_{split}{round_}_{name}.parquet")
        summary = summarise(res)
        with start_run("phase-4-agents", f"{split}{round_}-{name}"):
            mlflow.log_params({"split": split, "seed": seed, "llm": team.cfg["llm"]["model"]})
            mlflow.log_metrics(summary)
        rows.append({"team": name, **summary})
    with pl.Config(tbl_cols=20, tbl_rows=30):
        print(pl.DataFrame(rows).transpose(include_header=True, column_names="team"))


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
    sub.add_parser("predict-bgl", help="Phase 3: BGL forecast, rungs 0 to 3 (validation only)")
    sub.add_parser("score-test-bgl", help="Phase 3: score the locked test months, once")
    deep = sub.add_parser("deep-bgl", help="Phase 3: LSTM or LoRA (needs `uv sync --extra deep`)")
    deep.add_argument("--model", choices=["lstm", "lora"], required=True)
    rep = sub.add_parser("repeat-deep", help="Phase 3b: LSTM or LoRA again with other seeds")
    rep.add_argument("--model", choices=["lstm", "lora"], required=True)
    rep.add_argument("--seeds", type=int, nargs="+", help="default: every seed in the config")
    sub.add_parser("alarm-margin", help="Phase 3b: how strict must an alarm limit be?")
    wat = sub.add_parser("watch-chips", help="Phase 3b: daily list of chips likely to fail")
    wat.add_argument("--split", choices=["validation", "test"], default="validation")
    sub.add_parser("second-look", help="Phase 3b: score seeds and stricter limits on test, once")
    inv = sub.add_parser("investigate", help="Phase 4: agents investigate one moment in BGL")
    inv.add_argument("--at", required=True, help='for example "2005-12-01 10:00"')
    inv.add_argument("--no-llm", action="store_true", help="use the fixed-logic baseline")
    app = sub.add_parser("approve", help="Phase 4: answer an incident that is waiting for you")
    app.add_argument("--run", required=True)
    app.add_argument("--decision", choices=["yes", "no"], required=True)
    app.add_argument("--note", default="")
    eva = sub.add_parser("evaluate-agents", help="Phase 4: score the agents on known cases")
    eva.add_argument("--split", choices=["validation", "test"], default="validation")
    eva.add_argument("--round", type=int, default=1, help="each round uses new cases")
    eva.add_argument("--fixes", help="comma list that replaces `fixes` in configs/agents.yaml")
    sub.add_parser("prepare", help="Phase 5: build the data the dashboard needs, if missing")
    mon = sub.add_parser("monitor", help="Phase 5: weekly drift, and monthly retraining compared")
    mon.add_argument("--charts", action="store_true", help="also redraw the charts in docs/")
    srv = sub.add_parser("serve", help="Phase 5: the live dashboard at http://localhost:8000")
    srv.add_argument("--host", help="default 127.0.0.1: only this computer")
    srv.add_argument("--port", type=int)
    srv.add_argument("--no-llm", action="store_true", help="write reports without Gemini")
    srv.add_argument("--open", action="store_true", help="open the page in your browser")
    args = p.parse_args(argv)
    if args.cmd == "prepare":
        prepare()
        return 0
    if args.cmd == "monitor":
        monitor(args.charts)
        return 0
    if args.cmd == "serve":
        serve(args.host, args.port, args.no_llm, args.open)
        return 0
    if args.cmd == "investigate":
        investigate(args.at, not args.no_llm)
        return 0
    if args.cmd == "approve":
        from signalforge.agents.runner import Team

        state = Team(use_llm=False).decide(args.run, args.decision == "yes", args.note)
        print("Incident raised." if state.approved else "Report rejected. Saved as feedback.")
        return 0
    if args.cmd == "evaluate-agents":
        evaluate_agents(args.split, args.round, args.fixes)
        return 0
    if args.cmd == "detect-hdfs":
        detect_hdfs()
        return 0
    if args.cmd == "correlate-bgl":
        correlate_bgl()
        return 0

    if args.cmd == "score-test-bgl":
        score_test_bgl()
        return 0
    if args.cmd == "deep-bgl":
        deep_bgl(args.model)
        return 0
    if args.cmd == "alarm-margin":
        alarm_margin()
        return 0
    if args.cmd == "watch-chips":
        watch_chips(args.split)
        return 0
    if args.cmd == "second-look":
        second_look()
        return 0
    if args.cmd == "repeat-deep":
        first = _models_cfg()["seed"]
        every = range(first, first + _models_cfg()["repeat"]["seeds"])
        repeat_deep(args.model, args.seeds or list(every))
        return 0
    if args.cmd == "predict-bgl":
        predict_bgl()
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
