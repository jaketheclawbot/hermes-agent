"""Carried (Jake): Hermes runs from an external venv (no committed PM environment). A tool store that
appears later in the home (an unattended plugin update or an LSP install provisions one) must not make
every cron ``.py`` script fail with "dependency environment interpreter is missing": the running
interpreter already has the dependencies, so the script runs there, exactly as with no store.
The #123044 guard stays: a run on the bare store Python itself still refuses.
"""
import json
import sys
from pathlib import Path

import pytest

from cron import scheduler_script


def _stray_store(root: Path, python_target: Path | None = None) -> Path:
    entry = "python-3.14.9+20261021-linux-x64"
    bin_dir = root / entry / "bin"
    bin_dir.mkdir(parents=True)
    py = bin_dir / "python3"
    if python_target is not None:
        py.symlink_to(python_target)
    else:
        py.write_text("#!/bin/sh\n")
        py.chmod(0o755)
    (root / "facts.json").write_text(json.dumps({"schema": 1, "packages": {"python": {"entry": entry}}}))
    return py


@pytest.fixture
def script(tmp_path):
    path = tmp_path / "job.py"
    path.write_text("print('ok')\n")
    return path


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX cron script path")
def test_stray_store_beside_an_external_venv_runs_on_the_running_interpreter(tmp_path, monkeypatch, script):
    store = tmp_path / "home" / "tools"
    _stray_store(store)
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    from hermes_cli._launchers import resolve_store_python
    from pm.environments import project_python
    repo = Path(scheduler_script.project_root_str())
    assert resolve_store_python(repo) is not None  # the store is found...
    assert not project_python(repo).is_file()      # ...but names no environment for this tree
    argv, env = scheduler_script._posix_cron_script_argv(script)
    assert argv == [sys.executable, str(script)] and env == {}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX cron script path")
def test_running_on_the_bare_store_python_still_refuses(tmp_path, monkeypatch, script):
    store = tmp_path / "home" / "tools"
    _stray_store(store, python_target=Path(sys.executable).resolve())
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    with pytest.raises(RuntimeError, match="dependency environment interpreter is missing"):
        scheduler_script._posix_cron_script_argv(script)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX cron script path")
def test_interpreter_without_the_dependencies_still_refuses(tmp_path, monkeypatch, script):
    store = tmp_path / "home" / "tools"
    _stray_store(store)
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "httpx" else real(name, *a))
    with pytest.raises(RuntimeError, match="dependency environment interpreter is missing"):
        scheduler_script._posix_cron_script_argv(script)
