"""Triage: code, not the LLM, decides how sure we are and whether a report may ring as an alarm.

Two independent witnesses are compared with the report:
    similarity     does the closest past incident tell the same story?
    track record   did these errors come with incidents before, or mostly without?

An "incident" that neither witness supports, or a "no incident" that either one contradicts, is
not thrown away and does not wake anyone: it becomes a low-priority "needs a look" note."""

from signalforge.agents.state import State, Triage


def triage(state: State, cfg: dict) -> Triage:
    c, kind = cfg["triage"], state.report.incident_type
    risky = state.track_share >= c["track_share"]
    facts = (
        f"closest past incident: {state.closest_type} (similarity {state.similarity:.2f}); "
        f"at best {state.track_share:.0%} of earlier appearances of these errors came with an "
        "incident"
    )
    if state.report.verdict == "incident":
        votes = (state.closest_type == kind) + risky
        confidence = ("low", "medium", "high")[votes]
        level = "alarm" if votes else "needs_a_look"
    else:
        doubts = (state.closest_type != "none") + risky
        confidence = ("high", "low", "low")[doubts]
        level = "needs_a_look" if doubts else "quiet"
    return Triage(level=level, confidence=confidence, why=facts)
