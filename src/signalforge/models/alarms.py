"""Score a forecast the way an on-call engineer feels it: alarms, not rows.

A step whose score reaches the threshold raises an alarm. The alarm then stays silent for
`horizon` minutes, because it already covers that time. An alarm is true when an episode
starts between `min_lead` and `horizon` minutes later, and false otherwise.
"""

from datetime import timedelta

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score


class AlarmScorer:
    def __init__(self, steps: pl.DataFrame, episodes: pl.DataFrame, min_lead: int, horizon: int):
        """`steps` are the quiet steps of one split, `episodes` the episodes in that split."""
        self.minute = steps["t"].dt.epoch("s").to_numpy() / 60
        self.to_next = steps["target_minutes_to_next"].to_numpy()
        self.next_id = steps["target_next_episode"].to_numpy()
        self.y = (self.to_next >= min_lead) & (self.to_next < horizon)
        self.horizon = horizon
        self.ids = set(episodes["episode"].cast(pl.Int64).to_list())
        days = (steps["t"].max() - steps["t"].min()) / timedelta(days=1)
        self.days = max(days, 1e-9)

    def alarms(self, scores: np.ndarray, threshold: float) -> np.ndarray:
        """Row numbers where an alarm is raised."""
        out, silent_until = [], -np.inf
        for i in np.flatnonzero(scores >= threshold):
            if self.minute[i] >= silent_until:
                out.append(i)
                silent_until = self.minute[i] + self.horizon
        return np.array(out, dtype=int)

    def at(self, scores: np.ndarray, threshold: float) -> dict[str, float]:
        a = self.alarms(scores, threshold)
        hit = a[self.y[a]]
        caught = set(self.next_id[hit].tolist()) & self.ids
        return {
            "episodes": len(self.ids),
            "caught": len(caught),
            "recall": len(caught) / max(len(self.ids), 1),
            "alarms": len(a),
            "precision": len(hit) / len(a) if len(a) else 0.0,
            "false_per_day": (len(a) - len(hit)) / self.days,
            "lead_min": float(np.median(self.to_next[hit])) if len(hit) else 0.0,
            "pr_auc": float(average_precision_score(self.y, scores)),
        }

    def threshold(self, scores: np.ndarray, budget: float, candidates: int = 150) -> float:
        """The cut-off that catches most episodes within `budget` false alarms per day."""
        return self.thresholds(scores, [budget], candidates)[0]

    def thresholds(self, scores: np.ndarray, budgets: list[float], candidates: int = 150):
        """`threshold` for several budgets at once: each cut-off is only scored once."""
        order = np.sort(scores)[::-1]
        top = np.unique(np.geomspace(1, len(order), candidates).astype(int)) - 1
        tried = [(float(thr), *self.at_fast(scores, thr)) for thr in np.unique(order[top])[::-1]]
        out = []
        for budget in budgets:
            best, best_key = np.inf, (0, 0.0)
            for thr, caught, false in tried:
                if false <= budget and (caught, -false) > best_key:
                    best, best_key = thr, (caught, -false)
            out.append(best)
        return out

    def at_fast(self, scores: np.ndarray, threshold: float) -> tuple[int, float]:
        a = self.alarms(scores, threshold)
        ok = self.y[a]
        caught = len(set(self.next_id[a[ok]].tolist()) & self.ids)
        return caught, float((~ok).sum()) / self.days

    def random_caught(self, n_alarms: int, rng: np.random.Generator) -> int:
        """Episodes caught by `n_alarms` alarms at random quiet steps (same silence rule)."""
        taken: list[int] = []
        for i in rng.permutation(len(self.y)):
            if len(taken) == n_alarms:
                break
            if all(abs(self.minute[i] - self.minute[j]) >= self.horizon for j in taken):
                taken.append(i)
        hit = [i for i in taken if self.y[i]]
        return len(set(self.next_id[hit].tolist()) & self.ids)
