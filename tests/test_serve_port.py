"""Starting the dashboard when its usual port is taken."""

import socket

import pytest
import uvicorn

from signalforge import cli


@pytest.fixture
def started(monkeypatch):
    """Record the port instead of starting the service."""
    ports = []

    class Fake:
        def start(self):
            pass

    monkeypatch.setattr(cli, "make_replay", lambda use_gemini: Fake())
    monkeypatch.setattr("signalforge.serve.app.create_app", lambda replay: "app")
    monkeypatch.setattr(uvicorn.Server, "run", lambda self: ports.append(self.config.port))
    return ports


def test_a_taken_port_is_skipped_unless_asked_for(started, monkeypatch):
    monkeypatch.setattr(cli, "_in_use", lambda p: p in (8000, 8001))
    monkeypatch.setattr(cli, "_is_signalforge", lambda p: False)
    cli.serve(None, None, True, False)
    assert started == [8002]
    with pytest.raises(SystemExit, match="8001"):
        cli.serve(None, 8001, True, False)


def test_a_second_start_only_points_to_the_first(started, monkeypatch):
    monkeypatch.setattr(cli, "_in_use", lambda p: p == 8000)
    monkeypatch.setattr(cli, "_is_signalforge", lambda p: True)
    cli.serve(None, None, True, False)
    assert started == []


def test_in_use():
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
        assert cli._in_use(port)
    assert not cli._in_use(port)
