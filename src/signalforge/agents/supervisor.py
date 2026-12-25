"""Supervisor: reads the first evidence and decides which specialists are worth calling."""

from signalforge.agents.llm import Llm
from signalforge.agents.state import Plan, State
from signalforge.agents.tools import Toolbox

SYSTEM = """You lead a team that investigates one hour of logs from the BlueGene/L supercomputer.
Decide which specialists to call:
- correlation: finds the racks involved and similar past incidents
- predictor: reports what the (weak) forecasts said earlier in the hour
- investigator: reads raw log lines and works out the likely cause
Call correlation and investigator whenever error messages look out of the ordinary. If the hour
is routine, call only what you need to rule an incident out. This machine writes many
FATAL and ERROR lines in normal operation, so a level alone does not mean an incident."""


def run(state: State, tools: Toolbox, llm: Llm | None) -> None:
    if llm is None:
        state.queue = ["correlation", "predictor", "investigator"]
        return
    plan = llm.ask(state, SYSTEM, state.evidence_text(), Plan)
    state.queue = list(dict.fromkeys(plan.agents))
