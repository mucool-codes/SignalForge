"""The live engine must agree with the offline code while knowing only the past."""

import asyncio
import json
import random
from datetime import datetime, timedelta

import polars as pl
import pytest
from fastapi.testclient import TestClient

from signalforge.agents.state import Claim, Report, State, Triage
from signalforge.correlation.episodes import build_episodes
from signalforge.features.bgl_windows import build_windows
from signalforge.models.alarms import AlarmScorer
from signalforge.serve.app import create_app, events
from signalforge.serve.engine import DAY, Engine
from signalforge.serve.replay import Replay
from signalforge.serve.reports import CallBudget, Reports
from signalforge.serve.source import Checkpoints, LogSource, build_checkpoints

DAY0 = datetime(2005, 7, 1)
RULE = 7


@pytest.fixture(scope="module")
def log(tmp_path_factory):
    """Four days: background chatter, 14 bursts of alerts, and a rule message now and then."""
    rng = random.Random(1)
    rows = []

    def line(minute, node, alert=False, tpl=1, level="INFO"):
        rows.append((DAY0 + timedelta(minutes=minute), node, alert, tpl, level))

    for _ in range(3000):
        line(rng.uniform(1, 5700), f"R{rng.randrange(8)}0-M0-N0-C:J02-U01")
    for _ in range(14):
        at = rng.uniform(100, 5600)
        chip = f"R{rng.randrange(2)}1-M0-N0-C:J02-U01"
        for _ in range(rng.choice([1, 5, 40])):
            line(at + rng.uniform(0, 50), chip, True, 9, "FATAL")
    for _ in range(25):
        line(rng.uniform(100, 5600), "R20-M0-N0-C:J02-U01", False, RULE)
    df = pl.DataFrame(rows, schema=["timestamp", "node", "is_alert", "template_id", "level"],
                      orient="row").sort("timestamp")  # fmt: skip
    df = df.with_columns(
        timestamp=pl.col("timestamp").dt.cast_time_unit("us"),
        line_no=pl.int_range(pl.len()),
        message=pl.lit("m"),
        label=pl.when("is_alert").then(pl.lit("KERNMC")).otherwise(pl.lit("-")),
    )
    path = tmp_path_factory.mktemp("log") / "bgl_full.parquet"
    df.write_parquet(path)
    return path


def stream(path, minutes: float):
    source = LogSource(path)
    engine, end = Engine(source.first, [RULE]), DAY0 + 4 * DAY
    warnings, incidents, lines = {}, {}, {}
    while engine.now < end:
        to = min(engine.now + timedelta(minutes=minutes), end)
        for name, d in engine.advance(source.between(engine.now, to), to):
            if name == "warning":
                warnings[d["id"]] = d
            elif name == "incident":
                incidents[d["id"]] = d
            elif name == "bins":
                lines.update({(b["t"], b["rack"]): (b["lines"], b["alerts"]) for b in d["bins"]})
    return warnings, incidents, lines, engine.repeat_chips()


def test_slices_of_any_size_give_the_same_answers(log):
    assert stream(log, 1440) == stream(log, 7.3) == stream(log, 0.9)


def test_live_matches_offline(log):
    warnings, incidents, lines, _ = stream(log, 3)
    offline = build_episodes(log, 30, "2005-10-01", "2005-11-15")
    assert [i["start"] for i in incidents.values()] == offline["start"].to_list()
    assert [i["alert_lines"] for i in incidents.values()] == offline["alert_lines"].to_list()
    assert sum(n for n, _ in lines.values()) == pl.read_parquet(log).height

    steps = build_windows(log, [RULE], 60, 30).filter("quiet")
    s = AlarmScorer(steps, offline, 5, 60)
    fired = steps["t"][s.alarms((steps[f"tpl_{RULE}"] > 0).to_numpy().astype(float), 1).tolist()]
    assert len(fired) > 5
    assert [w["t"] for w in warnings.values()] == fired.to_list()


def test_engine_refuses_lines_from_the_future(log):
    source = LogSource(log)
    engine = Engine(source.first, [RULE])
    with pytest.raises(ValueError, match="future"):
        engine.advance(source.day(DAY0), DAY0 + timedelta(hours=1))
    assert "label" not in source.day(DAY0).columns


class FakeTeam:
    cfg = {"incident_types": {"processor_memory": {"labels": ["KERNMC"]}}}

    def investigate(self, as_of):
        report = Report(verdict="incident", incident_type="power", racks=["R11"], summary="s",
                        claims=[Claim(text="c", evidence=["E1"])], next_step="n")  # fmt: skip
        return State(as_of=as_of, report=report,
                     triage=Triage(level="alarm", confidence="medium", why="w"))  # fmt: skip


@pytest.fixture
def replay(log, tmp_path):
    source = LogSource(log)
    build_checkpoints(source, Engine(source.first, [RULE]), tmp_path / "ck.pkl")
    build_episodes(log, 30, "2005-10-01", "2005-11-15").write_parquet(
        tmp_path / "bgl_episodes.parquet"
    )
    cfg = {
        "start_day": "2005-07-02",
        "speed": 300,
        "speeds": [1, 1000],
        "forecast": {},
        "reports": {"minutes_into_incident": 5, "gemini_calls_per_day": 9},
    }
    team = {"rules": FakeTeam()}
    return Replay(
        Checkpoints(tmp_path / "ck.pkl", source),
        cfg,
        lambda cb: Reports(tmp_path, tmp_path, cfg["reports"], cb, team),
    )


def finish(replay):
    replay.reports.pool.submit(lambda: None).result()


def test_nothing_after_the_clock_is_sent(replay):
    now = DAY0 + timedelta(days=2, hours=9, minutes=17)
    replay.jump(now)
    snap = replay.snapshot()
    assert snap["bins"] and all(b["t"] < now for b in snap["bins"])
    assert all(i["last_alert"] < now for i in snap["incidents"])
    assert all(w["t"] <= now for w in snap["warnings"])


def test_jumping_equals_playing(replay):
    replay.jump(DAY0 + DAY)
    replay.set(playing=True, speed=1000)
    for _ in range(60):
        replay.tick(0.9)
    played = replay.snapshot()
    replay.jump(replay.engine.now)
    jumped = replay.snapshot()
    for key in ("incidents", "warnings"):
        assert played[key] == jumped[key]
    by = lambda b: (b["t"], b["rack"] or "")  # noqa: E731
    assert sorted(played["bins"], key=by) == sorted(jumped["bins"], key=by)


def test_experts_answer_only_after_the_decision(replay):
    client = TestClient(create_app(replay), base_url="http://localhost")
    client.post("/api/replay", json={"at": "2005-07-03T23:00:00"})
    finish(replay)
    state = client.get("/api/state").json()
    assert state["reports"] and "KERNMC" not in json.dumps(state)
    assert "experts_type" not in json.dumps(state)
    incident = state["reports"][0]["incident"]
    answer = client.post("/api/decision", json={"incident": incident, "approve": False})
    assert answer.json()["experts_type"] == "processor_memory"
    assert (
        client.post("/api/decision", json={"incident": incident, "approve": True}).status_code
        == 409
    )
    assert client.post("/api/decision", json={"incident": 999, "approve": True}).status_code == 404
    shown = {r["incident"]: r["decision"] for r in client.get("/api/state").json()["reports"]}
    assert shown.pop(incident)["approve"] is False
    assert not any(shown.values())


def test_stream_starts_with_a_snapshot(replay):
    async def first_two():
        stream = events(replay)
        first = await anext(stream)
        replay.set(speed=500)
        return first, await anext(stream)

    a, b = asyncio.run(first_two())
    assert a.startswith("event: snapshot\ndata: {")
    assert b.startswith("event: clock") and '"speed": 500' in b


def test_other_sites_are_refused(replay):
    client = TestClient(create_app(replay), base_url="http://evil.example")
    assert client.get("/api/state").status_code == 400


def test_call_budget(tmp_path):
    b = CallBudget(tmp_path / "calls.json", 10)
    b.spend(4)
    b.spend(3)
    assert b.left() == 3


def test_health(replay):
    client = TestClient(create_app(replay), base_url="http://localhost")
    assert client.get("/api/health").status_code == 404
    (replay.reports.gold / "health.json").write_text('{"weeks": []}')
    assert client.get("/api/health").json() == {"weeks": [], "hdfs": []}
