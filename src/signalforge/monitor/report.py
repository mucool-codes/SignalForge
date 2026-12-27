"""The numbers behind the Model health page and the Phase 5 report."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from signalforge.viz import BLUE, INK, ORANGE, QUIET, style


def health(numbers, messages, limit: float, results: pl.DataFrame, rule: dict, luck: dict) -> dict:
    """Everything the page needs, ready for JSON."""
    plans = (
        results.group_by("model", "plan", maintain_order=True)
        .agg(
            pl.len().alias("runs"),
            *(pl.col("caught").pipe(f).alias(f"caught_{n}") for n, f in _SPREAD.items()),
            pl.col("false_per_day").median(),
            pl.col("pr_auc").median(),
            pl.col("alarms").median(),
        )
        .to_dicts()
    )
    for p in plans:
        p["caught_by_luck"] = luck[round(p["alarms"])]
    weeks = messages.join(
        numbers.with_columns(pl.col("week").dt.truncate("1d")).select(
            "week", "score", "most_changed", pl.col("different").alias("numbers_different")
        ),
        on="week",
        how="left",
    )
    return {
        "weeks": weeks.rename({"different": "messages_different"}).to_dicts(),
        "score_limit": limit,
        "kinds_limit": messages.filter(pl.col("period") == "train")["unseen_kinds"].max(),
        "retraining": {
            "incidents": results["episodes"][0],
            "rule": {k: rule[k] for k in ("caught", "alarms", "false_per_day")}
            | {"caught_by_luck": luck[rule["alarms"]]},
            "plans": plans,
        },
    }


_SPREAD = {
    "lowest": lambda c: c.min(),
    "median": lambda c: c.median(),
    "highest": lambda c: c.max(),
}


def save(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, default=str, indent=1))


def charts(data: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    style()
    weeks = data["weeks"]
    x = np.arange(len(weeks))
    names = [f"{w['week']:%d %b}" for w in weeks]
    first_later = next(i for i, w in enumerate(weeks) if w["period"] == "later")

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, layout="constrained")
    for ax, key, limit, title in (
        (axes[0], "unseen_kinds", data["kinds_limit"], "New kinds of message per week"),
        (axes[1], "score", data["score_limit"], "Change in the counts the models use (PSI)"),
    ):
        y = [w[key] or 0 for w in weeks]
        ax.bar(x, y, width=0.62, color=[ORANGE if v > limit else BLUE for v in y])
        ax.axhline(limit, color=QUIET, lw=1, ls="--")
        ax.annotate(
            "oddest training week",
            (0, limit),
            xytext=(-12, 4),
            textcoords="offset points",
            color=QUIET,
            fontsize=9,
        )
        ax.axvline(first_later - 0.5, color=QUIET, lw=0.8)
        ax.set_ylim(0, max(*y, limit) * 1.15)
        ax.set_axisbelow(True)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].annotate("later weeks", (first_later - 0.4, axes[0].get_ylim()[1] * 0.9), color=QUIET)
    axes[1].set_xticks(x[::2], names[::2], rotation=45, ha="right")
    fig.savefig(out / "drift.png")
    plt.close(fig)

    r = data["retraining"]
    rows = [("Rule from Phase 2", r["rule"]["caught"], None, r["rule"]["caught_by_luck"])]
    for p in r["plans"]:
        label = f"{p['model'].replace('_', ' ').replace('lightgbm team', 'LightGBM')}, {p['plan']}"
        spread = (p["caught_lowest"], p["caught_highest"]) if p["runs"] > 1 else None
        rows.append((label[0].upper() + label[1:], p["caught_median"], spread, p["caught_by_luck"]))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    y = np.arange(len(rows))
    ax.barh(y, [v[1] for v in rows], height=0.55, color=BLUE)
    for i, (_, value, spread, luck) in enumerate(rows):
        if spread:
            ax.plot(spread, (i, i), color=INK, lw=1.5)
        ax.plot(luck, i, "o", color=ORANGE, ms=8, mec="white", mew=1.5,
                label="Random alarms, same number" if i == 0 else None)  # fmt: skip
        end = max(value, luck, spread[1] if spread else 0)
        ax.annotate(f"{value:.0f}", (end, i), xytext=(9, -4), textcoords="offset points")
    ax.set_yticks(y, [v[0] for v in rows])
    ax.set_title(f"Incidents warned about, of {r['incidents']} (October to 3 January)")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08))
    fig.savefig(out / "retraining.png")
    plt.close(fig)
