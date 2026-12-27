"""Does fresh data help? One model is trained once and left alone. Others are retrained at the
start of every month, on everything so far or only on recent days.

Every version gets its alarm limit the same way: train on data up to 30 days before the
cut-off, then set the limit on those 30 days. All are scored on exactly the same months.

Retraining also renews the list of known messages. Without that, a retrained model could never
use a message that appeared after the first training.
"""

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from signalforge.models.alarms import AlarmScorer

START = datetime.min


def compare(
    tables: dict[datetime, pl.DataFrame],
    features,
    episodes: pl.DataFrame,
    models: dict,
    end: datetime,
    budget: float,
    recent_days: int,
    min_lead: int,
    horizon: int,
    limit_days: int = 30,
) -> tuple[pl.DataFrame, dict]:
    """`tables` maps each cut-off (the start of a month) to the quiet steps built with the
    messages known by then. `models` maps (name, seed) to a function that returns an unfitted
    model."""
    months = sorted(tables)
    cut = timedelta(minutes=horizon)

    def part(steps, lo, hi):
        return steps.filter((pl.col("t") >= lo) & (pl.col("t") < hi - cut))

    def scorer(p, lo, hi):
        ep = episodes.filter((pl.col("start") >= lo) & (pl.col("start") < hi))
        return AlarmScorer(p, ep, min_lead, horizon)

    def x(p):
        return p.select(features(p)).to_numpy()

    def train(make, cutoff, days):
        """A model and its alarm limit, both from data before `cutoff`."""
        b = cutoff - timedelta(days=limit_days)
        a = b - timedelta(days=days) if days else START
        steps = tables[cutoff]
        past, limit = part(steps, a, b), part(steps, b, cutoff)
        m = make().fit(x(past), scorer(past, START, cutoff).y)
        s = m.predict_proba(x(limit))[:, 1]
        return m, scorer(limit, b, cutoff).threshold(s, budget)

    spans = list(zip(months, [*months[1:], end], strict=True))
    whole = pl.concat([part(tables[months[0]], a, b) for a, b in spans])
    final = scorer(whole, months[0], end)
    rows, margins = [], {}
    plans = {"left alone": None, "retrained, all data": 0, f"retrained, last {recent_days} days": recent_days}  # fmt: skip
    for (name, seed), make in models.items():
        for plan, days in plans.items():
            fitted, over, raw, limits = None, [], [], []
            for month, stop in spans:
                if fitted is None or days is not None:
                    fitted, trained_on = train(make, month, days or 0), month
                m, thr = fitted
                limits.append(thr)
                s = m.predict_proba(x(part(tables[trained_on], month, stop)))[:, 1]
                raw.append(s)
                over.append((s >= thr).astype(float))
            r = final.at(np.concatenate(over), 1.0)
            r["pr_auc"] = final.at(np.concatenate(raw), np.inf)["pr_auc"]
            rows.append({"model": name, "seed": seed, "plan": plan, "limits": limits, **r})
            margins[name, seed, plan] = np.concatenate(over)
    return pl.DataFrame(rows), {"scorer": final, "alarms": margins, "steps": whole}
