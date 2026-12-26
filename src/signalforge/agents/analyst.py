"""Analyst: lists the messages that are unusual for the past week. No LLM."""

from signalforge.agents.state import State
from signalforge.agents.tools import Toolbox


def run(state: State, tools: Toolbox) -> None:
    tools.unusual()
    if tools.cfg["fixes"]["history_check"]:
        tools.track_record()
