"""Carried gateway.doctor_scope: identity resolves at call time, and Doctor is never promoted."""
from pathlib import Path

import pytest


@pytest.fixture
def scope(monkeypatch):
    import gateway.doctor_scope as scope
    monkeypatch.setattr(scope, "_doctor_launch", None)
    return scope


def _point(monkeypatch, scope, home: Path):
    monkeypatch.setattr(scope, "get_routing_process_hermes_home", lambda: home)


def test_import_does_not_resolve_the_home(monkeypatch):
    import importlib
    import hermes_constants
    calls = []
    monkeypatch.setattr(hermes_constants, "get_routing_process_hermes_home", lambda: calls.append(1) or Path("/x"))
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: Path("/x"))  # no home= kwarg
    import gateway.doctor_scope as scope
    importlib.reload(scope)
    try:
        assert calls == []
    finally:
        monkeypatch.undo()
        importlib.reload(scope)


def test_non_doctor_resolves_at_call_time_without_root_lookup(monkeypatch, scope, tmp_path):
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: pytest.fail("not needed"))
    _point(monkeypatch, scope, tmp_path / "profiles" / "jake")
    assert scope.is_doctor() is False
    assert scope.homes() == [] and scope.current_store_allowed() is True


def test_doctor_home_and_sticky_restriction(monkeypatch, scope, tmp_path):
    doctor = tmp_path / "profiles" / "doctor"
    (doctor / "cron").mkdir(parents=True)
    (tmp_path / "config.yaml").write_text("{}")
    _point(monkeypatch, scope, doctor)
    assert scope.is_doctor() is True
    assert scope.homes() == [("doctor", doctor)]
    # The process home later points elsewhere: still Doctor (restricted), never the host scheduler.
    _point(monkeypatch, scope, tmp_path)
    assert scope.is_doctor() is True
    assert scope.homes() == []
    assert scope.current_store_allowed() is False


def test_unresolvable_launch_is_restricted(monkeypatch, scope, tmp_path):
    def boom(self, *a, **k):
        raise OSError("gone")
    _point(monkeypatch, scope, tmp_path / "x")
    monkeypatch.setattr(Path, "resolve", boom)
    assert scope.is_doctor() is True
