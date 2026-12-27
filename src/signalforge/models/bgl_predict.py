"""BGL forecasting: rungs 0 to 3 of the model ladder, tuned on train and validation only.

Every model writes its validation and test scores to `data/gold/bgl_scores/`. Only
`score_all(..., "test")` compares test scores with what really happened, once, at the end.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import polars as pl
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from signalforge.features import bgl_windows as bw
from signalforge.models.alarms import AlarmScorer


@dataclass
class Task:
    """One lookback's table, cut into splits, plus everything needed to score it."""

    parts: dict[str, pl.DataFrame]
    features: list[str]
    min_lead: int
    horizon: int

    def x(self, split: str, rows: np.ndarray | None = None) -> np.ndarray:
        a = self.parts[split].select(self.features).to_numpy()
        return a if rows is None else a[rows]

    def y(self, split: str) -> np.ndarray:
        return bw.label(self.parts[split], self.min_lead, self.horizon).to_numpy()


def load_task(gold: Path, lookback: int, cfg: dict) -> Task:
    df = pl.read_parquet(gold / f"bgl_windows_{lookback}.parquet")
    b, h = cfg["bgl"], cfg["predict"]["horizon_minutes"]
    parts = bw.split_steps(df, b["train_end"], b["validation_end"], h)
    return Task(parts, bw.feature_names(df), b["min_lead_minutes"], h)


def scorer(task: Task, episodes: pl.DataFrame, split: str) -> AlarmScorer:
    return AlarmScorer(
        task.parts[split], episodes.filter(pl.col("split") == split), task.min_lead, task.horizon
    )


def rule_scores(task: Task, split: str, precursors: list[int]) -> np.ndarray:
    """Rung 0: any of the Phase 2 warning templates in the lookback window."""
    cols = [f"tpl_{t}" for t in precursors if f"tpl_{t}" in task.features]
    return (
        task.parts[split].select(pl.max_horizontal(cols) > 0).to_series().to_numpy().astype(float)
    )


def logistic(seed: int):
    return make_pipeline(
        StandardScaler(), LogisticRegression(alpha=300, max_iter=1000, random_state=seed)
    )


def forest(trees: int, seed: int):
    return RandomForestClassifier(trees, min_samples_leaf=20, n_jobs=-1, random_state=seed)


def walk_forward(task: Task, folds: list[list[str]]):
    """Yield (train rows, block rows) over train + validation, always training on the past."""
    t = pl.concat([task.parts["train"]["t"], task.parts["validation"]["t"]])
    for lo, hi in folds:
        a, b = datetime.fromisoformat(lo), datetime.fromisoformat(hi)
        yield (
            (t < a - timedelta(minutes=task.horizon)).to_numpy(),
            ((t >= a) & (t < b)).to_numpy(),
        )


def tune_lightgbm(tasks: dict[int, Task], cfg: dict) -> optuna.Study:
    """Optuna: maximise PR-AUC relative to the base rate (1.0 = guessing), averaged over the
    walk-forward blocks. The number of trees comes from early stopping."""
    p, seed = cfg["predict"], cfg["seed"]
    data = {}
    for lb, task in tasks.items():
        x = np.concatenate([task.x("train"), task.x("validation")])
        y = np.concatenate([task.y("train"), task.y("validation")])
        data[lb] = (x, y, list(walk_forward(task, p["folds"])))

    def objective(trial: optuna.Trial) -> float:
        lb = trial.suggest_categorical("lookback", list(tasks))
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 4, 32),
            "min_child_samples": trial.suggest_int("min_child_samples", 50, 1000, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.9),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 100, log=True),
        }
        x, y, blocks = data[lb]
        lifts, trees = [], []
        for tr, va in blocks:
            m = lgbm(params | {"n_estimators": 400}, seed)
            m.fit(
                x[tr],
                y[tr],
                eval_X=x[va],
                eval_y=y[va],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            pred = m.predict_proba(x[va])[:, 1]
            lifts.append(average_precision_score(y[va], pred) / y[va].mean())
            trees.append(m.best_iteration_ or 400)
        trial.set_user_attr("lifts", [round(v, 3) for v in lifts])
        trial.set_user_attr("n_estimators", max(int(np.median(trees)), 10))
        return float(np.mean(lifts))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=p["optuna_trials"])
    return study


def lgbm(params: dict, seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        **params,
        subsample=0.7,
        subsample_freq=1,
        metric="average_precision",
        random_state=seed,
        verbose=-1,
    )


def lgbm_team(params: dict, seed: int, size: int) -> VotingClassifier:
    """The same model trained with `size` different seeds, scores averaged. With so few
    episodes, one seed alone catches anywhere from 2 to 9 of them by luck."""
    members = [(f"seed_{i}", lgbm(params, seed + i)) for i in range(size)]
    return VotingClassifier(members, voting="soft")


def save_scores(
    gold: Path, name: str, task: Task, scores: dict[str, np.ndarray], folder: str = "bgl_scores"
) -> None:
    out = gold / folder
    out.mkdir(parents=True, exist_ok=True)
    pl.concat(
        [
            task.parts[s].select("t").with_columns(split=pl.lit(s), score=pl.Series(v))
            for s, v in scores.items()
        ]
    ).write_parquet(out / f"{name}.parquet")


def score_all(gold: Path, task: Task, episodes: pl.DataFrame, split: str, budget: float):
    """One row per saved model. Thresholds always come from validation."""
    val = scorer(task, episodes, "validation")
    target = scorer(task, episodes, split)
    rows = []
    for f in sorted((gold / "bgl_scores").glob("*.parquet")):
        s = pl.read_parquet(f)
        v = s.filter(pl.col("split") == "validation")["score"].to_numpy()
        thr = 1.0 if f.stem == "rule" else val.threshold(v, budget)
        x = s.filter(pl.col("split") == split)["score"].to_numpy()
        rows.append({"model": f.stem, "threshold": thr, **target.at(x, thr)})
    # What luck alone would give: random scores at the same alarm budget.
    rng = np.random.default_rng(0)
    luck = []
    for _ in range(100):
        v, x = rng.random(len(val.y)), rng.random(len(target.y))
        luck.append(target.at(x, val.threshold(v, budget, candidates=40)))
    mean = {k: float(np.mean([r[k] for r in luck])) for k in luck[0]}
    for row in rows:
        # Share of random runs with the SAME number of alarms that catch at least as many
        # episodes. A model that rings more often must also beat more random ringing.
        runs = [target.random_caught(row["alarms"], rng) for _ in range(500)]
        row["luck"] = float(np.mean([r >= row["caught"] for r in runs]))
    rows.append({"model": "random_guessing", "threshold": 0.0, **mean, "luck": 0.5})
    return pl.DataFrame(rows, infer_schema_length=None, strict=False).sort(
        "recall", descending=True
    )


def caught_by_group(
    gold: Path, task: Task, episodes: pl.DataFrame, spread: pl.DataFrame, split: str, results
) -> pl.DataFrame:
    """Episodes caught per model, split by how widely the episode spread in its first minutes."""
    sc = scorer(task, episodes, split)
    ep = (
        episodes.filter(pl.col("split") == split)
        .with_columns(pl.col("episode").cast(pl.Int64))
        .join(spread.with_columns(pl.col("episode").cast(pl.Int64)), on="episode", how="left")
        .with_columns(
            group=pl.when(pl.col("racks") >= 5)
            .then(pl.lit("5+ racks"))
            .when(pl.col("nodes") <= 1)
            .then(pl.lit("one node"))
            .otherwise(pl.lit("in between"))
        )
    )
    out = ep.group_by("group").len("episodes").sort("group")
    for row in results.filter(pl.col("model") != "random_guessing").iter_rows(named=True):
        f = pl.read_parquet(gold / "bgl_scores" / f"{row['model']}.parquet")
        a = sc.alarms(f.filter(pl.col("split") == split)["score"].to_numpy(), row["threshold"])
        ids = set(sc.next_id[a[sc.y[a]]].tolist())
        hits = ep.filter(pl.col("episode").is_in(list(ids))).group_by("group").len(row["model"])
        out = out.join(hits, on="group", how="left").with_columns(pl.col(row["model"]).fill_null(0))
    return out
