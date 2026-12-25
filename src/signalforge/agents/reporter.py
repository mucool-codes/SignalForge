"""Reporter: writes the report, and rewrites it until the evidence check passes."""

import re

from signalforge.agents.checks import check_report, remove_unproven
from signalforge.agents.llm import Llm
from signalforge.agents.state import Claim, Report, State
from signalforge.agents.tools import Toolbox

SYSTEM = """You write the incident report for the engineer on call at the BlueGene/L supercomputer.
Use only the evidence and the investigator's findings. Every claim must cite evidence ids, and every
number, rack or node must be copied exactly from the evidence it cites; do not calculate new
numbers. Say "no_incident" when the hour looks routine: a false alarm at night costs trust.
Forecasts are weak evidence. Loud is not the same as serious: one job started with a wrong
file name writes a thousand lines, while a hardware fault or crash may write a single one. When
several problems are mixed, name the one that matches past incidents.
These are not incidents, however many lines they write: a user's own mistake (a program file that is
missing, too large, not executable or not permitted, or a wrong job setting) and planned service
(PrepareForService, a Service Action). Nobody needs to be woken for them.
List the most affected rack first. Incident types:
{types}"""


def baseline(state: State, tools: Toolbox) -> Report:
    """No LLM: trust the most similar past incident if it is similar enough."""
    best = next(iter(tools.matches(1)), None)
    where = next(e for e in state.evidence if e.tool == "locations")
    similar = next(e for e in state.evidence if e.tool == "similar_incidents")
    hit = best is not None and best["similarity"] >= tools.cfg["match_threshold"]
    racks = re.findall(r"^rack (R\d\d)", where.text, flags=re.M)[:3] if hit else []
    text = (
        f"The closest past incident has similarity {best['similarity']:.2f}."
        if best and best["similarity"] > 0
        else "No past incident looks like this hour."
    )
    return Report(
        verdict="incident" if hit else "no_incident",
        incident_type=best["type"] if hit else "none",
        racks=racks,
        confidence="medium",
        summary=text,
        claims=[Claim(text=text, evidence=[similar.id])],
        next_step="Read the raw lines of the listed racks." if hit else "Nothing to do.",
    )


def run(state: State, tools: Toolbox, llm: Llm | None, rewrites: int) -> None:
    if llm is None:
        state.report = baseline(state, tools)
        return
    types = "\n".join(f"- {k}: {v['means']}" for k, v in tools.cfg["incident_types"].items())
    system = SYSTEM.format(types=types)
    base = f"{state.evidence_text()}\n\nInvestigator's findings:\n{state.findings or 'not asked'}"
    prompt = base
    for attempt in range(rewrites + 1):
        report = llm.ask(state, system, prompt, Report)
        problems = check_report(report, state.evidence)
        if attempt == 0:
            state.first_draft_problems = problems
        if not problems:
            break
        prompt = (
            f"{base}\n\nYour last draft:\n{report.model_dump_json()}\n\n"
            "The evidence check refused it. Fix exactly these problems:\n- " + "\n- ".join(problems)
        )
    else:
        report, state.removed_claims = remove_unproven(report, state.evidence)
    state.report = report
