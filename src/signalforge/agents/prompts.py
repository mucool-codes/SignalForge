"""Guidance shared by the Investigator and the Reporter, switched on in `configs/agents.yaml`."""

NOT_INCIDENTS = """
These are not incidents, however many lines they write: a user's own mistake (a program file that is
missing, too large, not executable or not permitted, or a wrong job setting) and planned service
(PrepareForService, a Service Action). Nobody needs to be woken for them."""

TRACK_RECORD = """
The track_record shows how often each error appeared before, and how often an incident began at the
same time. An error that appeared many times with no incident is weak evidence of one, even if it
is FATAL. An error that nearly always came with an incident is strong evidence."""


def guidance(system: str, cfg: dict) -> str:
    text = NOT_INCIDENTS if cfg["fixes"]["not_incidents"] else ""
    if cfg["fixes"]["history_check"]:
        text += TRACK_RECORD
    return system.replace("{not_incidents}", text)
