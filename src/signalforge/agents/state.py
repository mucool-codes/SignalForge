"""The one typed object every agent reads and writes."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

IncidentType = Literal[
    "processor_memory",
    "power",
    "network",
    "file_system",
    "job_io",
    "kernel_crash",
    "control_system",
    "none",
]
Specialist = Literal["correlation", "predictor", "investigator"]


class Evidence(BaseModel):
    id: str  # E1, E2, ... in the order the tools ran
    tool: str
    text: str


class Plan(BaseModel):
    """The Supervisor's answer."""

    agents: list[Specialist] = Field(description="Agents to run next, in order. Empty = none.")
    reason: str


class Claim(BaseModel):
    text: str = Field(description="One factual sentence. Copy numbers exactly from the evidence.")
    evidence: list[str] = Field(description="Ids of the evidence that supports it, such as E2.")


class Report(BaseModel):
    verdict: Literal["incident", "no_incident"]
    incident_type: IncidentType = Field(description="'none' when the verdict is no_incident.")
    racks: list[str] = Field(description="Racks where the incident is, such as R12. May be empty.")
    confidence: Literal["low", "medium", "high"]
    summary: str = Field(description="Two or three plain sentences for the engineer on call.")
    claims: list[Claim]
    next_step: str = Field(description="One thing the engineer should check first.")


class State(BaseModel):
    as_of: datetime  # nobody on the team may see a log line at or after this moment
    evidence: list[Evidence] = []
    queue: list[str] = []
    done: list[str] = []
    planned: bool = False
    findings: str = ""
    report: Report | None = None
    first_draft_problems: list[str] = []  # what the evidence check found before any rewrite
    removed_claims: int = 0
    llm_calls: int = 0
    tokens: int = 0
    approved: bool | None = None

    def evidence_text(self) -> str:
        return "\n\n".join(f"[{e.id}] {e.tool}\n{e.text}" for e in self.evidence)
