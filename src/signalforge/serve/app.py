"""The web service: the page, its data, and the buttons.
The data format is in docs/service.md."""

import asyncio
import json
import queue
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from signalforge.serve.replay import Replay

WEB = Path(__file__).parent / "web"
RACKS = [f"R{row}{col}" for row in range(8) for col in range(8)]


class ReplayChange(BaseModel):
    playing: bool | None = None
    speed: float | None = Field(default=None, gt=0)
    at: datetime | None = None


class Decision(BaseModel):
    incident: int
    approve: bool
    note: str = Field(default="", max_length=2000)


def create_app(replay: Replay) -> FastAPI:
    app = FastAPI(title="SignalForge")
    # Another website open in the same browser must not reach this service under its own name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.get("/")
    def page():
        return FileResponse(WEB / "index.html")

    @app.get("/api/summary")
    def summary():
        return {
            "first_day": replay.checkpoints.first.date(),
            "last_day": replay.checkpoints.last.date(),
            "speeds": replay.cfg["speeds"],
            "racks": RACKS,
            "forecast": replay.cfg["forecast"],
        }

    @app.get("/api/health")
    def health():
        path = replay.reports.gold / "health.json"
        if not path.exists():
            raise HTTPException(404, "run `signalforge monitor` first")
        return {**json.loads(path.read_text()), "hdfs": replay.cfg.get("hdfs", [])}

    @app.get("/api/state")
    def state():
        return replay.snapshot()

    @app.post("/api/replay")
    def change(c: ReplayChange):
        if c.at and c.at.tzinfo:
            raise HTTPException(422, "log times have no time zone")
        return replay.set(c.playing, c.speed, c.at)

    @app.post("/api/decision")
    def decide(d: Decision):
        try:
            return replay.reports.decide(d.incident, d.approve, d.note)
        except KeyError as e:
            raise HTTPException(404, "no such incident on this day") from e
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/api/stream")
    async def stream():
        return StreamingResponse(
            events(replay), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    app.mount("/web", StaticFiles(directory=WEB), name="web")
    return app


async def events(replay: Replay):
    """Server-sent events: a snapshot, then every change."""
    q = replay.listen()
    idle = 0
    try:
        while not replay.closed:
            try:
                item = q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.05)
                idle += 1
                if idle % 300 == 0:  # every 15 quiet seconds, so the connection stays open
                    yield ": still here\n\n"
                continue
            if item is None:
                return
            idle = 0
            name, data = item
            yield f"event: {name}\ndata: {json.dumps(jsonable_encoder(data))}\n\n"
    finally:
        replay.leave(q)
