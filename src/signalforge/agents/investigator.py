"""Investigator: picks tools, follows the evidence and suggests a likely cause."""

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from signalforge.agents.llm import DATA_RULE, Llm
from signalforge.agents.state import State
from signalforge.agents.tools import Toolbox

SYSTEM = """You investigate one hour of logs from the BlueGene/L supercomputer. Decide whether an
incident started in the last few minutes and what most likely caused it. Use the tools to test your
idea, then stop. Look for evidence against it too: this machine writes many FATAL and ERROR lines
in normal operation. A new, rare error in the last minutes, or a strong match with a past incident,
points to an incident. Loud is not the same as serious: one job started with a wrong
file name writes a thousand lines, while a hardware fault or crash may write a single one. When
several problems are mixed, name the one that matches past incidents.
These are not incidents, however many lines they write: a user's own mistake (a program file that is
missing, too large, not executable or not permitted, or a wrong job setting) and planned service
(PrepareForService, a Service Action). Nobody needs to be woken for them.
Finish with at most 6 sentences: your conclusion, the racks, and the evidence ids (such as E3) that
support it."""


def _tools(box: Toolbox) -> list:
    @tool
    def raw_lines(template_id: int) -> str:
        """Read the latest raw log lines of one message template."""
        return box.lines(template_id)

    @tool
    def locations(template_ids: list[int]) -> str:
        """Count which racks and nodes wrote the given templates."""
        return box.locations(template_ids)

    @tool
    def similar_incidents() -> str:
        """Find past incidents that started with the same messages, with their types."""
        return box.similar()

    return [raw_lines, locations, similar_incidents]


def run(state: State, tools: Toolbox, llm: Llm | None, rounds: int) -> None:
    if llm is None:
        return  # the baseline decides from the similarity search alone
    available = {t.name: t for t in _tools(tools)}
    model = llm.model.bind_tools(list(available.values()))
    messages = [SystemMessage(f"{SYSTEM}\n\n{DATA_RULE}"), HumanMessage(state.evidence_text())]
    for _ in range(rounds):
        answer = llm.call(state, model, messages)
        messages.append(answer)
        if not answer.tool_calls:
            break
        for c in answer.tool_calls:
            try:
                result = available[c["name"]].invoke(c["args"])
            except Exception as e:  # a bad argument is feedback for the LLM, not a crash
                result = f"tool error: {e}"
            messages.append(ToolMessage(result, tool_call_id=c["id"]))
    else:
        messages.append(HumanMessage("Stop using tools and write your conclusion now."))
        answer = llm.call(state, llm.model, messages)
    state.findings = answer.text if isinstance(answer.text, str) else answer.text()
