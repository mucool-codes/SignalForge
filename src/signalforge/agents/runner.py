"""Run the team on one moment, and store what the person decides."""

import sqlite3
from datetime import datetime
from pathlib import Path

import polars as pl
import yaml
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from signalforge.agents.graph import build_graph
from signalforge.agents.llm import Llm, make_chat_model
from signalforge.agents.state import State
from signalforge.agents.tools import Toolbox, build_history
from signalforge.config import ROOT, load_settings

# The only classes a saved run may bring back to life.
SERDE = JsonPlusSerializer(
    allowed_msgpack_modules=[
        ("signalforge.agents.state", n) for n in ("Evidence", "Report", "Claim", "Triage")
    ]
)


class Team:
    def __init__(self, use_llm: bool = True):
        settings = load_settings()
        self.cfg = yaml.safe_load((ROOT / "configs" / "agents.yaml").read_text())
        self.data = ROOT / settings.data_dir
        self.silver, self.gold = settings.silver_dir(), self.data / "gold"
        if not (self.gold / "bgl_incident_templates.parquet").exists():
            build_history(self.silver, self.gold, self.cfg["evaluation"]["minutes_into_incident"])
        self.llm = None
        if use_llm:
            model = make_chat_model(self.cfg, self.data / "llm_cache.db")
            self.llm = Llm(model, self.cfg["limits"]["llm_calls_per_run"])

    def saver(self) -> SqliteSaver:
        """Paused runs live in a file, so a person can answer tomorrow, after a restart."""
        db = sqlite3.connect(self.data / "agent_runs.db", check_same_thread=False)
        return SqliteSaver(db, serde=SERDE)

    def investigate(self, as_of: datetime, run_id: str | None = None) -> State:
        """With a run id the run is saved and can be approved later; without, it is a test."""
        tools = Toolbox(as_of, self.silver, self.gold, self.cfg)
        saver = self.saver() if run_id else InMemorySaver(serde=SERDE)
        graph = build_graph(tools, self.llm, self.cfg, saver)
        thread = {"configurable": {"thread_id": run_id or "test"}}
        graph.invoke(State(as_of=as_of), thread)
        return State(**graph.get_state(thread).values)

    def decide(self, run_id: str, approve: bool, note: str = "") -> State:
        """Resume a paused run with the person's answer and keep it as a feedback label."""
        graph = build_graph(None, None, self.cfg, self.saver())
        thread = {"configurable": {"thread_id": run_id}}
        if graph.get_state(thread).next != ("approval",):
            raise ValueError(f"run {run_id!r} is not waiting for approval")
        graph.invoke(Command(resume=approve), thread)
        state = State(**graph.get_state(thread).values)
        save_feedback(self.gold / "agent_feedback.parquet", run_id, state, note)
        return state


def save_feedback(path: Path, run_id: str, state: State, note: str) -> None:
    row = pl.DataFrame(
        {
            "run_id": [run_id],
            "as_of": [state.as_of],
            "level": [state.triage.level],
            "confidence": [state.triage.confidence],
            "incident_type": [state.report.incident_type],
            "racks": [",".join(state.report.racks)],
            "summary": [state.report.summary],
            "approved": [state.approved],
            "note": [note],
            "decided_at": [datetime.now()],
        }
    )
    if path.exists():
        row = pl.concat([pl.read_parquet(path), row])
    row.write_parquet(path)


def show(state: State) -> str:
    r, t = state.report, state.triage
    lines = [
        f"{t.level.replace('_', ' ').upper()}  confidence: {t.confidence}  ({t.why})",
        f"{r.verdict}  type: {r.incident_type}  racks: {', '.join(r.racks) or '-'}",
        r.summary,
        *[f"  - {c.text} [{', '.join(c.evidence)}]" for c in r.claims],
        f"Next step: {r.next_step}",
        f"({state.llm_calls} LLM calls, {state.tokens} tokens, agents: {' > '.join(state.done)})",
    ]
    return "\n".join(lines)
