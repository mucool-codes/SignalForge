"""HDFS anomaly detection: the first three rungs of the model ladder.

Rung 0  rule: flag a block that contains a template never seen in a normal training block
Rung 1  no labels: PCA on TF-IDF weighted counts (as in Xu et al. 2009) and Isolation Forest
Rung 2  labels: logistic regression and random forest, with class weights

Every model outputs a score (higher = more suspicious). The cut-off is chosen on the
validation split; the test split is only scored at the end.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from signalforge.models.evaluation import best_threshold, score


@dataclass
class Data:
    cols: list[str]
    X: dict[str, np.ndarray]
    y: dict[str, np.ndarray]
    ids: dict[str, np.ndarray]


def load(df: pl.DataFrame) -> Data:
    cols = [c for c in df.columns if c.startswith("t")]
    X, y, ids = {}, {}, {}
    for part in ("train", "validation", "test"):
        sub = df.filter(pl.col("split") == part)
        X[part] = sub.select(cols).to_numpy().astype(float)
        y[part] = sub["is_anomaly"].to_numpy()
        ids[part] = sub["block_id"].to_numpy()
    return Data(cols, X, y, ids)


def rule_scores(d: Data) -> tuple[dict, list[str]]:
    seen_in_normal = (d.X["train"][~d.y["train"]] > 0).any(axis=0)
    unseen = ~seen_in_normal
    out = {p: (d.X[p][:, unseen] > 0).sum(axis=1).astype(float) for p in ("validation", "test")}
    return out, [c for c, u in zip(d.cols, unseen, strict=True) if u]


def _scaled(d: Data):
    scaler = StandardScaler().fit(np.log1p(d.X["train"]))
    return {p: scaler.transform(np.log1p(d.X[p])) for p in d.X}


def pca_scores(d: Data, max_components: int, seed: int) -> tuple[dict, int]:
    """PCA learns the few main directions of normal behaviour from the training blocks
    (labels unused). A block's score is its squared prediction error: how much of it those
    directions cannot explain. TF-IDF weighting makes rare templates count for more.
    The number of components is chosen on validation PR-AUC, never on test."""
    present = (d.X["train"] > 0).mean(axis=0)
    idf = np.log(1 / np.clip(present, 1e-6, None))
    W = {p: d.X[p] * idf for p in d.X}
    mu = W["train"].mean(axis=0)

    best = (-1.0, 0, {})
    for k in range(1, max_components + 1):
        pca = PCA(n_components=k, random_state=seed).fit(W["train"] - mu)

        def spe(w, pca=pca):
            z = w - mu
            return ((z - pca.inverse_transform(pca.transform(z))) ** 2).sum(axis=1)

        scores = {p: spe(W[p]) for p in ("validation", "test")}
        ap = average_precision_score(d.y["validation"], scores["validation"])
        if ap > best[0]:
            best = (ap, k, scores)
    return best[2], best[1]


def iforest_scores(d: Data, trees: int, seed: int) -> dict:
    Z = _scaled(d)
    model = IsolationForest(n_estimators=trees, random_state=seed, n_jobs=-1).fit(Z["train"])
    return {p: -model.score_samples(Z[p]) for p in ("validation", "test")}


def logreg_scores(d: Data, seed: int) -> dict:
    Z = _scaled(d)
    model = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    model.fit(Z["train"], d.y["train"])
    return {p: model.predict_proba(Z[p])[:, 1] for p in ("validation", "test")}


def forest_scores(d: Data, trees: int, seed: int) -> tuple[dict, np.ndarray]:
    model = RandomForestClassifier(
        n_estimators=trees, class_weight="balanced_subsample", random_state=seed, n_jobs=-1
    )
    model.fit(d.X["train"], d.y["train"])
    scores = {p: model.predict_proba(d.X[p])[:, 1] for p in ("validation", "test")}
    return scores, model.feature_importances_


def evaluate(d: Data, scores: dict, fixed_threshold: float | None = None) -> dict:
    t = (
        fixed_threshold
        if fixed_threshold is not None
        else best_threshold(d.y["validation"], scores["validation"])
    )
    return {
        "threshold": t,
        "validation": score(d.y["validation"], scores["validation"], t),
        "test": score(d.y["test"], scores["test"], t),
    }


def signature_purity(df: pl.DataFrame) -> dict[str, float]:
    """If every distinct set of templates maps to one label, the label is a fixed rule of
    which templates appear, and a model only has to memorise that rule."""
    cols = [c for c in df.columns if c.startswith("t")]
    sig = df.select(
        pl.concat_str([(pl.col(c) > 0).cast(pl.Int8).cast(pl.String) for c in cols]).alias("sig"),
        "is_anomaly",
    )
    g = sig.group_by("sig").agg(n=pl.len(), anomaly_share=pl.col("is_anomaly").mean())
    mixed = g.filter((pl.col("anomaly_share") > 0) & (pl.col("anomaly_share") < 1))
    return {
        "signatures": g.height,
        "mixed_signatures": mixed.height,
        "blocks_in_mixed_signatures": int(mixed["n"].sum()),
        "share_blocks_with_pure_signature": 1 - mixed["n"].sum() / df.height,
    }
