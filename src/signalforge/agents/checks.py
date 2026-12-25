"""The evidence check: code, not an LLM, decides whether a report may be shown.

It proves that every cited id exists and that every number, rack and node in a claim appears in
the evidence it cites. It cannot prove that the reasoning is right."""

import re

from signalforge.agents.state import Claim, Evidence, Report

NUMBER = re.compile(r"(?<![\w-])\d+(?:[.:,-]\d+)*")
PLACE = re.compile(r"\bR\d\d(?:-[A-Z]\w*)*(?::J\d+-U\d+)?")


def _clean(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def _missing(text: str, support: str) -> list[str]:
    text, support = _clean(text), _clean(support)
    known = set(NUMBER.findall(support))
    known |= {p for n in known for p in re.split(r"[:,-]", n)}
    known |= {n[:5] for n in known if re.fullmatch(r"\d\d:\d\d:\d\d", n)}  # 10:22 for 10:22:40
    places = [p for p in PLACE.findall(text) if p not in support]
    ids_removed = re.sub(r"\bE\d+\b", "", PLACE.sub("", text))
    return places + [n for n in NUMBER.findall(ids_removed) if n not in known]


def check_claim(claim: Claim, evidence: dict[str, Evidence]) -> list[str]:
    unknown = [i for i in claim.evidence if i not in evidence]
    if unknown or not claim.evidence:
        return [f"claim {claim.text!r} cites {unknown or 'no evidence'}"]
    support = "\n".join(evidence[i].text for i in claim.evidence)
    bad = _missing(claim.text, support)
    return [f"claim {claim.text!r}: {bad} not found in {claim.evidence}"] if bad else []


def check_report(report: Report, evidence: list[Evidence]) -> list[str]:
    by_id = {e.id: e for e in evidence}
    everything = "\n".join(e.text for e in evidence)
    problems = [p for c in report.claims for p in check_claim(c, by_id)]
    if not report.claims:
        problems.append("the report makes no claims, so nothing supports it")
    if bad := _missing(report.summary, everything):
        problems.append(f"summary: {bad} not found in any evidence")
    if bad := [r for r in report.racks if r not in everything]:
        problems.append(f"racks {bad} not found in any evidence")
    if (report.verdict == "incident") != (report.incident_type != "none"):
        problems.append("verdict and incident_type disagree")
    return problems


def remove_unproven(report: Report, evidence: list[Evidence]) -> tuple[Report, int]:
    """Last resort after the rewrites: keep only what the check can prove."""
    by_id = {e.id: e for e in evidence}
    everything = "\n".join(e.text for e in evidence)
    good = [c for c in report.claims if not check_claim(c, by_id)]
    fixed = report.model_copy(
        update={
            "claims": good,
            "racks": [r for r in report.racks if r in everything],
            "confidence": "low",
        }
    )
    if report.verdict == "no_incident" or report.incident_type == "none":
        fixed.verdict, fixed.incident_type = "no_incident", "none"
    if _missing(report.summary, everything):
        fixed.summary = " ".join(c.text for c in good) or "No claim could be verified."
    return fixed, len(report.claims) - len(good)
