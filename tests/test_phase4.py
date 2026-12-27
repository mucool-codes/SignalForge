from datetime import datetime, timedelta

import polars as pl
import pytest
import yaml
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from signalforge.agents.checks import check_report, remove_unproven
from signalforge.agents.graph import build_graph
from signalforge.agents.llm import LimitReached, Llm
from signalforge.agents.state import Claim, Evidence, Report, State
from signalforge.agents.tools import Toolbox, build_history
from signalforge.agents.triage import triage
from signalforge.config import ROOT

T0 = datetime(2005, 6, 1)
CRASH = T0 + timedelta(days=3)
CFG = yaml.safe_load((ROOT / "configs" / "agents.yaml").read_text())


def _world(tmp_path, future_message="ok"):
    """Ten days of routine lines, one past kernel crash, and the same crash again on day 9."""
    rows = [(T0 + timedelta(minutes=20 * i), "R01-M0-N0", "INFO", 1, "ok") for i in range(720)]
    for when in (CRASH, T0 + timedelta(days=9)):
        rows += [(when + timedelta(seconds=s), "R07-M0-N1", "FATAL", 2, "panic") for s in (1, 2)]
    rows += [(T0 + timedelta(days=9, minutes=7), "R55-M0-N1", "FATAL", 3, future_message)]
    pl.DataFrame(
        rows, schema=["timestamp", "node", "level", "template_id", "message"], orient="row"
    ).with_columns(
        component=pl.lit("KERNEL"),
        is_alert=pl.col("level") == "FATAL",
        label=pl.when(pl.col("level") == "FATAL").then(pl.lit("KERNPAN")).otherwise(pl.lit("-")),
    ).sort("timestamp").write_parquet(tmp_path / "bgl_full.parquet")
    pl.DataFrame(
        {"template_id": [1, 2, 3], "template": ["ok", "kernel panic", "later"]}
    ).write_parquet(tmp_path / "bgl_full_templates.parquet")
    starts = [CRASH, T0 + timedelta(days=9)]
    pl.DataFrame(
        {
            "episode": [1, 2],
            "start": [s + timedelta(seconds=1) for s in starts],
            "end": [s + timedelta(seconds=2) for s in starts],
            "first_type": ["KERNPAN"] * 2,
            "first_node": ["R07-M0-N1"] * 2,
            "nodes": [1, 1],
        }
    ).write_parquet(tmp_path / "bgl_episodes.parquet")
    build_history(tmp_path, tmp_path, 5)
    return tmp_path


@pytest.fixture
def world(tmp_path, monkeypatch):
    # The forecast tool needs the trained model, which CI does not have.
    monkeypatch.setattr(Toolbox, "forecast", lambda self: self.add("forecast", "Rule: quiet."))
    return _world(tmp_path)


def _look(box):
    box.activity(), box.unusual(), box.locations(), box.similar(), box.lines(2), box.lines(3)
    box.track_record()
    return [e.text for e in box.evidence]


def test_tools_cannot_see_the_future_or_the_labels(tmp_path):
    now = T0 + timedelta(days=9, minutes=5)
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    a = _look(Toolbox(now, _world(tmp_path / "a"), tmp_path / "a", CFG))
    b = _look(Toolbox(now, _world(tmp_path / "b", "CHANGED"), tmp_path / "b", CFG))
    assert a == b
    assert "R55" not in "".join(a) and "KERNPAN" not in "".join(a)
    # The incident happening now must not appear in its own history.
    assert "incident 1 " in a[3] and "incident 2 " not in a[3]


def _run(world, minutes, llm=None):
    now = T0 + timedelta(days=9) + timedelta(minutes=minutes)
    graph = build_graph(Toolbox(now, world, world, CFG), llm, CFG, InMemorySaver())
    thread = {"configurable": {"thread_id": "t"}}
    graph.invoke(State(as_of=now), thread)
    return graph, thread


def test_incident_waits_for_a_person(world):
    graph, thread = _run(world, 5)
    s = graph.get_state(thread)
    assert s.values["report"].incident_type == "kernel_crash"
    assert s.values["report"].racks == ["R07"]
    assert s.next == ("approval",) and s.values["approved"] is None
    graph.invoke(Command(resume=False), thread)
    assert graph.get_state(thread).values["approved"] is False


def test_quiet_time_raises_nothing(world):
    graph, thread = _run(world, -60)
    s = graph.get_state(thread)
    assert s.values["report"].verdict == "no_incident" and s.next == ()


EVIDENCE = [Evidence(id="E1", tool="x", text="12 lines on 3 nodes in rack R07 at 10:22:40")]


def _report(text, ids=("E1",), summary="Rack R07 failed."):
    return Report(
        verdict="incident",
        incident_type="power",
        racks=["R07"],
        summary=summary,
        claims=[Claim(text=text, evidence=list(ids))],
        next_step="Look.",
    )


@pytest.mark.parametrize(
    ("text", "ids", "ok"),
    [
        ("12 lines came from rack R07 at 10:22", ["E1"], True),
        ("Evidence E1 shows 3 nodes", ["E1"], True),
        ("13 lines came from rack R07", ["E1"], False),
        ("12 lines came from rack R08", ["E1"], False),
        ("12 lines came from rack R07", ["E9"], False),
        ("12 lines came from rack R07", [], False),
    ],
)
def test_evidence_check(text, ids, ok):
    assert (check_report(_report(text, ids), EVIDENCE) == []) is ok


def test_unproven_claims_are_removed():
    fixed, removed = remove_unproven(_report("99 nodes failed", summary="99 nodes"), EVIDENCE)
    assert removed == 1 and fixed.claims == [] and "99" not in fixed.summary


def test_call_limit():
    llm = Llm(model=None, max_calls=0)
    with pytest.raises(LimitReached):
        llm.call(State(as_of=T0), None, [])


@pytest.mark.parametrize(
    ("kind", "closest", "share", "level", "confidence"),
    [
        ("power", "power", 0.9, "alarm", "high"),
        ("power", "network", 0.9, "alarm", "medium"),
        ("job_io", "none", 0.0, "needs_a_look", "low"),  # only the LLM believes in it
        ("none", "none", 0.0, "quiet", "high"),
        ("none", "none", 0.9, "needs_a_look", "low"),  # the LLM waved away a risky error
        ("none", "power", 0.0, "needs_a_look", "low"),
    ],
)
def test_triage(kind, closest, share, level, confidence):
    r = _report("x")
    r.incident_type, r.verdict = kind, "no_incident" if kind == "none" else "incident"
    s = State(as_of=T0, report=r, closest_type=closest, similarity=0.9, track_share=share)
    t = triage(s, CFG)
    assert (t.level, t.confidence) == (level, confidence)


def test_track_record_counts_only_the_past(world):
    box = Toolbox(T0 + timedelta(days=9, minutes=5), world, world, CFG)
    assert box.error_history() == {2: (1, 1)}  # the day-3 crash, not the one happening now
