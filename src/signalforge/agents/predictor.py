"""Predictor: what the forecasts said before this moment. No LLM."""

from signalforge.agents.state import State
from signalforge.agents.tools import Toolbox


def run(state: State, tools: Toolbox) -> None:
    tools.forecast()
