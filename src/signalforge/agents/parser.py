"""Parser: counts what was written, using the Phase 1 templates. No LLM."""

from signalforge.agents.state import State
from signalforge.agents.tools import Toolbox


def run(state: State, tools: Toolbox) -> None:
    tools.activity()
