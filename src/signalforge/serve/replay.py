"""The replay clock. A background thread moves log time forward, feeds the engine the lines
that "just arrived" and sends every change to the open pages."""

import queue
import threading
import time
from datetime import datetime, timedelta

from signalforge.serve.source import Checkpoints


class Replay:
    def __init__(self, checkpoints: Checkpoints, cfg: dict, make_reports):
        self.checkpoints, self.cfg = checkpoints, cfg
        self.lock = threading.RLock()
        self.listeners: set[queue.Queue] = set()
        self.closed = False
        self.run, self.playing, self.speed = 0, False, cfg["speed"]
        self.wait = timedelta(minutes=cfg["reports"]["minutes_into_incident"])
        self.reports = make_reports(self._report_changed)
        self.jump(datetime.fromisoformat(cfg["start_day"]))

    # --- controls
    def jump(self, to: datetime) -> None:
        with self.lock:
            self.engine = self.checkpoints.at(to)
            self.run += 1
            self.reports.new_run(self.run)
            self._ask_for_reports()
            self._send("snapshot", self.snapshot())

    def set(self, playing=None, speed=None, at=None) -> dict:
        with self.lock:
            if speed is not None:
                self.speed = min(max(speed, 1), max(self.cfg["speeds"]))
            if at is not None:
                self.jump(at)
            if playing is not None:
                self.playing = playing and self.engine.now < self.checkpoints.last
            self._send("clock", self.clock())
            return {"run": self.run, **self.clock()}

    # --- the clock
    def tick(self, seconds: float) -> None:
        """Move log time forward by `seconds` of real time."""
        with self.lock:
            if not self.playing:
                return
            to = self.engine.now + timedelta(seconds=seconds * self.speed)
            if to >= self.checkpoints.last:
                to, self.playing = self.checkpoints.last, False
            lines = self.checkpoints.source.between(self.engine.now, to)
            for name, data in self.engine.advance(lines, to):
                self._send(name, data)
            self._ask_for_reports()
            self._send("clock", self.clock())

    def start(self) -> None:
        def loop():
            last = time.monotonic()
            while True:
                time.sleep(1 / self.cfg["updates_per_second"])
                now = time.monotonic()
                # After a hiccup (a laptop that slept) carry on, do not leap ahead.
                self.tick(min(now - last, 1.0))
                last = now

        threading.Thread(target=loop, daemon=True).start()

    def _ask_for_reports(self) -> None:
        """Once the clock is five minutes into an incident, the agents may look at it."""
        for inc in self.engine.incidents:
            if self.engine.now >= inc.start + self.wait:
                self.reports.request(self.run, inc.id, inc.start)

    # --- what the pages see
    def clock(self) -> dict:
        return {
            "now": self.engine.now,
            "speed": self.speed,
            "playing": self.playing,
            "active_incident": self.engine.active_incident(),
        }

    def snapshot(self) -> dict:
        with self.lock:
            shown = {i.id for i in self.engine.incidents}
            reports = [r for r in self.reports.all() if r["incident"] in shown]
            return {
                "run": self.run,
                "clock": self.clock(),
                **self.engine.snapshot(),
                "reports": reports,
            }

    def _report_changed(self, run: int, incident: int) -> None:
        with self.lock:
            if run == self.run:
                self._send("report", self.reports.view(incident))

    def listen(self) -> queue.Queue:
        with self.lock:
            q: queue.Queue = queue.Queue(maxsize=5000)
            q.put(("snapshot", self.snapshot()))
            self.listeners.add(q)
            return q

    def leave(self, q: queue.Queue) -> None:
        with self.lock:
            self.listeners.discard(q)

    def close(self) -> None:
        """Tell every open page's stream to finish. Takes no lock: it runs in a signal handler."""
        self.closed = True

    def _send(self, name: str, data: dict) -> None:
        for q in list(self.listeners):
            try:
                q.put_nowait((name, {"run": self.run, **data}))
            except queue.Full:  # a page that stopped reading; it reconnects for a snapshot
                self.listeners.discard(q)
                while not q.empty():
                    q.get_nowait()
                q.put_nowait(None)
