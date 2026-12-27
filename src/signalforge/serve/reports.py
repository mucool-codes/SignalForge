"""Agent reports for the live replay, written in the background.

Gemini writes the report while there are free calls left today. Without a key, or when the
calls run out, the fixed-logic team writes it, and the report says so.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from signalforge.agents.runner import Team, save_feedback
from signalforge.agents.state import State
from signalforge.agents.tools import type_of


class CallBudget:
    """Counts today's Gemini calls in a small file. Google's day starts at midnight Pacific."""

    def __init__(self, path: Path, limit: int):
        self.path, self.limit, self.lock = path, limit, threading.Lock()

    @staticmethod
    def today() -> str:
        return f"{datetime.now(ZoneInfo('America/Los_Angeles')):%Y-%m-%d}"

    def used(self) -> int:
        if not self.path.exists():
            return 0
        saved = json.loads(self.path.read_text())
        return saved["calls"] if saved["day"] == self.today() else 0

    def left(self) -> int:
        return self.limit - self.used()

    def spend(self, calls: int) -> None:
        with self.lock:
            self.path.write_text(json.dumps({"day": self.today(), "calls": self.used() + calls}))


class Reports:
    """One report per incident. `on_change(run, incident)` is called when one changes."""

    def __init__(self, data: Path, gold: Path, cfg: dict, on_change, teams: dict | None = None):
        self.cfg, self.gold, self.on_change = cfg, gold, on_change
        self.teams = teams if teams is not None else self._make_teams()
        self.budget = CallBudget(data / "gemini_calls.json", cfg["gemini_calls_per_day"])
        self.pool = ThreadPoolExecutor(1)  # one at a time: the free tier is slow anyway
        self.lock = threading.Lock()
        self.run = 0
        self.jobs: dict[int, dict] = {}
        self.states: dict[int, State] = {}
        self.decisions = self._saved_decisions()

    def _make_teams(self) -> dict:
        teams = {"rules": Team(use_llm=False)}
        if self.cfg["use_gemini"]:
            try:
                teams["gemini"] = Team(use_llm=True)
            except RuntimeError as e:  # no key in .env
                print(f"Reports will use our own rules: {e}")
        return teams

    # --- writing
    def new_run(self, run: int) -> None:
        with self.lock:
            self.run, self.jobs = run, {}

    def request(self, run: int, incident: int, start: datetime) -> None:
        with self.lock:
            if run != self.run or incident in self.jobs:
                return
            self.jobs[incident] = {"incident": incident, "status": "working"}
        self.pool.submit(self._write, run, incident, start)
        self.on_change(run, incident)

    def _write(self, run: int, incident: int, start: datetime) -> None:
        if run != self.run:  # the user jumped away while this one waited
            return
        as_of = start + timedelta(minutes=self.cfg["minutes_into_incident"])
        try:
            state, source, problem = self._investigate(as_of)
            job = {**self._view(state), "status": "ready", "source": source, "error": problem}
        except Exception as e:  # a report that fails must not stop the replay
            state, job = None, {"status": "failed", "error": f"{type(e).__name__}: {e}"[:300]}
        with self.lock:
            if run != self.run:
                return
            self.jobs[incident] = {"incident": incident, "written_at": as_of, **job}
            if state:
                self.states[incident] = state
        self.on_change(run, incident)

    def _investigate(self, as_of: datetime) -> tuple[State, str, str | None]:
        problem = None
        if "gemini" in self.teams:
            if self.budget.left() <= 0:
                problem = "Today's free Gemini calls are used up."
            else:
                team = self.teams["gemini"]
                before = team.llm.sent
                try:
                    return team.investigate(as_of), "gemini", None
                except Exception as e:
                    print(f"Gemini could not write the report, using our rules: {e}"[:300])
                    problem = "Gemini did not answer, so our own rules wrote this."
                finally:
                    self.budget.spend(team.llm.sent - before)
        return self.teams["rules"].investigate(as_of), "rules", problem

    @staticmethod
    def _view(state: State) -> dict:
        r, t = state.report, state.triage
        return {
            "verdict": r.verdict,
            "type": r.incident_type,
            "racks": r.racks,
            "summary": r.summary,
            "claims": [c.model_dump() for c in r.claims],
            "next_step": r.next_step,
            "evidence": [e.model_dump() for e in state.evidence],
            "level": t.level,
            "confidence": t.confidence,
            "confidence_why": t.why,
        }

    # --- reading
    def view(self, incident: int) -> dict:
        with self.lock:
            return {**self.jobs[incident], "decision": self.decisions.get(incident)}

    def all(self) -> list[dict]:
        with self.lock:
            return [{**j, "decision": self.decisions.get(i)} for i, j in self.jobs.items()]

    # --- the person's answer
    def decide(self, incident: int, approve: bool, note: str) -> dict:
        """Save approve or reject, and only then look up what the experts said."""
        with self.lock:
            if incident not in self.jobs:
                raise KeyError(incident)
            if self.jobs[incident]["status"] != "ready":
                raise ValueError("this incident has no finished report yet")
            if incident in self.decisions:
                raise ValueError("this incident is already decided")
            state = self.states[incident].model_copy(update={"approved": approve})
            save_feedback(self.gold / "agent_feedback.parquet", f"live-{incident}", state, note)
            answer = {
                "approve": approve,
                "decided_at": datetime.now(),
                "experts_type": self._experts_type(incident),
            }
            self.decisions[incident] = answer
        self.on_change(self.run, incident)
        return {"incident": incident, **answer}

    def _experts_type(self, incident: int) -> str:
        episodes = pl.read_parquet(self.gold / "bgl_episodes.parquet")
        label = episodes.filter(pl.col("episode").cast(pl.Int64) == incident)["first_type"].item()
        return type_of(self.teams["rules"].cfg).get(label, "none")

    def _saved_decisions(self) -> dict[int, dict]:
        path = self.gold / "agent_feedback.parquet"
        if not path.exists():
            return {}
        rows = pl.read_parquet(path).filter(pl.col("run_id").str.starts_with("live-"))
        out = {}
        for r in rows.iter_rows(named=True):
            incident = int(r["run_id"].removeprefix("live-"))
            out[incident] = {
                "approve": r["approved"],
                "decided_at": r["decided_at"],
                "experts_type": self._experts_type(incident),
            }
        return out
