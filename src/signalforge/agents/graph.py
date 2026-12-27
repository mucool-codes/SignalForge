"""The LangGraph graph: who runs when, and the pause for a human.

parser -> analyst -> supervisor -> (correlation | predictor | investigator)* -> reporter
       -> approval (pauses for a person unless the triage says "quiet")
"""

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from signalforge.agents import (
    analyst,
    correlation,
    investigator,
    parser,
    predictor,
    reporter,
    supervisor,
    triage,
)
from signalforge.agents.llm import Llm
from signalforge.agents.state import State
from signalforge.agents.tools import Toolbox


def build_graph(tools: Toolbox | None, llm: Llm | None, cfg: dict, checkpointer):
    limits = cfg["limits"]

    def node(name, work):
        def step(state: State) -> dict:
            tools.evidence = list(state.evidence)
            state = state.model_copy(deep=True)
            work(state)
            state.evidence = tools.evidence
            state.done.append(name)
            if state.queue and state.queue[0] == name:
                state.queue.pop(0)
            return {k: getattr(state, k) for k in State.model_fields}

        return step

    def report(state: State) -> None:
        reporter.run(state, tools, llm, limits["report_rewrites"])
        state.triage = triage.triage(state, cfg)

    def approval(state: State) -> dict:
        # LangGraph runs this node again from the top when the person answers, so nothing
        # that costs money or writes a file may sit above the interrupt.
        if state.triage.level == "quiet":
            return {"approved": None}
        ask = {"triage": state.triage.model_dump(), "report": state.report.model_dump()}
        return {"approved": bool(interrupt(ask))}

    g = StateGraph(State)
    g.add_node("parser", node("parser", lambda s: parser.run(s, tools)))
    g.add_node("analyst", node("analyst", lambda s: analyst.run(s, tools)))
    g.add_node("supervisor", node("supervisor", lambda s: supervisor.run(s, tools, llm)))
    g.add_node("correlation", node("correlation", lambda s: correlation.run(s, tools)))
    g.add_node("predictor", node("predictor", lambda s: predictor.run(s, tools)))
    g.add_node(
        "investigator",
        node(
            "investigator",
            lambda s: investigator.run(s, tools, llm, limits["investigator_rounds"]),
        ),
    )
    g.add_node(
        "reporter",
        node("reporter", report),
    )
    g.add_node("approval", approval)

    specialists = ["correlation", "predictor", "investigator"]

    def next_agent(state: State) -> str:
        return state.queue[0] if state.queue else "reporter"

    g.add_edge(START, "parser")
    g.add_edge("parser", "analyst")
    g.add_edge("analyst", "supervisor")
    for name in ["supervisor", *specialists]:
        g.add_conditional_edges(name, next_agent, [*specialists, "reporter"])
    g.add_edge("reporter", "approval")
    g.add_edge("approval", END)
    return g.compile(checkpointer=checkpointer)
