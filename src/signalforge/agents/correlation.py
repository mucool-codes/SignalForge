"""Correlation: which racks are involved, and which past incidents look the same. No LLM."""

from signalforge.agents.state import State
from signalforge.agents.tools import Toolbox


def run(state: State, tools: Toolbox) -> None:
    tools.locations()
    tools.similar()
