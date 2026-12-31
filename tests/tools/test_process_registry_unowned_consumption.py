"""A durable terminal outcome consumed with no owning parent turn is acknowledged at once.

Carried durability retains a notify_on_complete outcome (processes.json) until the parent turn that
observed it is accepted. A consumer outside any observation turn (a cron or worker agent, a bare
tool call) has no such turn, so the entry used to stay pending forever: its gateway watcher polled
without end and a restart replayed the handled result as a stale completion turn.
"""
import json

import pytest

from terminal_backends.process_registry import (
    ProcessRegistry, ProcessSession, begin_terminal_observation_turn, end_terminal_observation_turn,
)


@pytest.fixture
def registry(monkeypatch, tmp_path):
    import terminal_backends.process_registry as module
    monkeypatch.setattr(module, "CHECKPOINT_PATH", tmp_path / "processes.json")
    reg = ProcessRegistry()
    monkeypatch.setattr(module, "process_registry", reg)
    return reg


def _pending(registry, sid="proc", owner="owner"):
    event = dict(type="completion", session_id=sid, session_key=owner, command="true", exit_code=0, output="done")
    registry._pending_terminal_entries[sid] = dict(session_id=sid, terminal_event=event)
    registry._finished[sid] = ProcessSession(id=sid, command="true", exited=True, exit_code=0,
                                            session_key=owner, notify_on_complete=True)
    assert registry._write_checkpoint()


def _checkpointed(tmp_path):
    path = tmp_path / "processes.json"
    return json.dumps(json.loads(path.read_text())) if path.exists() else ""


@pytest.mark.parametrize("consume", ["log", "poll_ack", "wait"])
def test_consumption_outside_any_turn_acknowledges_the_durable_outcome(registry, tmp_path, consume):
    _pending(registry)
    {"log": lambda: registry.read_log("proc"),
     "poll_ack": lambda: registry.poll("proc", acknowledge=True),
     "wait": lambda: registry.wait("proc", timeout=1)}[consume]()
    assert registry.is_completion_consumed("proc")
    assert "proc" not in registry._pending_terminal_entries
    assert '"proc"' not in _checkpointed(tmp_path)  # a restart has nothing to replay


def test_consumption_inside_the_owning_turn_still_waits_for_acceptance(registry):
    _pending(registry)
    turn, token = begin_terminal_observation_turn("owner")
    try:
        registry.read_log("proc")
        assert "proc" in registry._pending_terminal_entries  # unchanged carried durability
    finally:
        end_terminal_observation_turn(turn, token)
    registry.acknowledge_consumed_terminal_notifications("owner", turn["observed"])
    assert "proc" not in registry._pending_terminal_entries


def test_failed_checkpoint_write_keeps_the_entry_on_the_retry_rail(registry, monkeypatch):
    _pending(registry)
    monkeypatch.setattr(registry, "_write_checkpoint", lambda: False)
    registry.read_log("proc")
    assert "proc" in registry._pending_terminal_entries
    assert "proc" in registry._accepted_terminal_ack_retries
    monkeypatch.setattr(registry, "_write_checkpoint", lambda: True)
    registry.retry_accepted_terminal_acknowledgements()
    assert "proc" not in registry._pending_terminal_entries
