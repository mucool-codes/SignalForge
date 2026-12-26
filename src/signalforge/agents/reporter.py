"""Reporter: writes the report, and rewrites it until the evidence check passes."""

import re

from signalforge.agents.checks import check_report, remove_unproven
from signalforge.agents.llm import Llm
from signalforge.agents.prompts import guidance
from signalforge.agents.state import Claim, Report, State
from signalforge.agents.tools import Toolbox

SYSTEM = """You write the incident report for the engineer on call at the BlueGene/L supercomputer.
Use only the evidence and the investigator's findings. Every claim must cite evidence ids, and every
number, rack or node must be copied exactly from the evidence it cites; do not calculate new
numbers. Say "no_incident" when the hour looks routine: a false alarm at night costs trust.
Forecasts are weak evidence. Loud is not the same as serious: one job started with a wrong
file name writes a thousand lines, while a hardware fault or crash may write a single one. When
several problems are mixed, name the one that matches past incidents.{not_incidents}
List the most affected rack first. Incident types:
{types}"""


SECOND_LOOK = """
A simple program that only compares messages with past incidents disagrees with your draft.
Your draft: {ours}. The program: {theirs}.
Argue against your own draft first. What ordinary cause would explain these messages? Does the
evidence show a fault in the machine itself, or a user's job or planned work that failed? If a
person was woken for this, would there be anything for them to repair? Then write the final report.
Keep your answer if the evidence still supports it; the program is often wrong on new problems."""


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
        summary=text,
        claims=[Claim(text=text, evidence=[similar.id])],
        next_step="Read the raw lines of the listed racks." if hit else "Nothing to do.",
    )


def _say(verdict: str, kind: str) -> str:
    return "no incident" if verdict == "no_incident" else f"an incident of type {kind}"


def write(state: State, llm: Llm, system: str, base: str, rewrites: int) -> Report:
    """Ask for a report, and ask again while the evidence check refuses it."""
    prompt = base
    for attempt in range(rewrites + 1):
        report = llm.ask(state, system, prompt, Report)
        problems = check_report(report, state.evidence)
        if attempt == 0 and state.report is None:
            state.first_draft_problems = problems
        if not problems:
            return report
        prompt = (
            f"{base}\n\nYour last draft:\n{report.model_dump_json()}\n\n"
            "The evidence check refused it. Fix exactly these problems:\n- " + "\n- ".join(problems)
        )
    report, removed = remove_unproven(report, state.evidence)
    state.removed_claims += removed
    return report


def run(state: State, tools: Toolbox, llm: Llm | None, rewrites: int) -> None:
    closest = tools.matches(3)
    state.track_share = tools.track_share()
    if closest:
        state.similarity = closest[0]["similarity"]
        if state.similarity >= tools.cfg["match_threshold"]:
            state.closest_type = closest[0]["type"]
    if llm is None:
        state.report = baseline(state, tools)
    else:
        types = "\n".join(f"- {k}: {v['means']}" for k, v in tools.cfg["incident_types"].items())
        system = guidance(SYSTEM, tools.cfg).replace("{types}", types)
        base = (
            f"{state.evidence_text()}\n\nInvestigator's findings:\n{state.findings or 'not asked'}"
        )
        state.report = write(state, llm, system, base, rewrites)
        if tools.cfg["fixes"]["second_look"] and state.report.incident_type != state.closest_type:
            state.second_look = True
            theirs = "no_incident" if state.closest_type == "none" else "incident"
            question = SECOND_LOOK.format(
                ours=_say(state.report.verdict, state.report.incident_type),
                theirs=_say(theirs, state.closest_type),
            )
            draft = f"\n\nYour draft:\n{state.report.model_dump_json()}\n"
            state.report = write(state, llm, system, base + draft + question, rewrites)
    state.same_type_matches = sum(m["type"] == state.report.incident_type for m in closest)
