"""Mac Doctor's gateway has one scheduling home, independent of routing.

Identity is resolved at call time (not import time) from the routing process
home: the pinned process home, else the process ``HERMES_HOME``, never a routed
turn's override. Once a process has been seen as Doctor it stays restricted, so
a later change of the process home (a registry rescan, an embedding host
mirroring a turn's profile into ``HERMES_HOME``) or a missing directory can
never promote Doctor to host scheduler.
"""
from __future__ import annotations

import threading
from pathlib import Path

from hermes_constants import get_routing_process_hermes_home

_latch = threading.Lock()
_doctor_launch: Path | None = None  # first launch home seen as Doctor; sticky for the process


def _doctor_path(path: Path) -> bool:
    return path.name.casefold() == "doctor" and path.parent.name.casefold() == "profiles"


def _launch() -> Path:
    return Path(get_routing_process_hermes_home())


def _launch_is_doctor(launch: Path) -> bool:
    if _doctor_path(launch):
        return True
    try:
        return _doctor_path(launch.resolve())
    except (OSError, RuntimeError):
        return True  # unresolved launch identity cannot claim host scheduling


def is_doctor() -> bool:
    """Whether this process is Doctor's gateway, resolved now; sticky once true."""
    global _doctor_launch
    if _doctor_launch is not None:
        return True
    launch = _launch()
    if not _launch_is_doctor(launch):
        return False
    with _latch:
        if _doctor_launch is None:
            _doctor_launch = launch
    return True


def _home() -> Path | None:
    """Doctor's own scheduling home, ``<root>/profiles/doctor`` of the launch it was seen at."""
    if not is_doctor():
        return None
    from hermes_constants import get_default_hermes_root
    return get_default_hermes_root(home=_doctor_launch) / "profiles" / "doctor"


def homes() -> list[tuple[str, Path]]:
    """Return a singleton or nothing. Never substitute the ambient home."""
    home = _home()
    if home is None or _doctor_launch != home or not home.is_absolute():
        return []
    try:
        if _launch() != home:
            return []
        if home.resolve(strict=True) != home or not home.is_dir():
            return []
        store = home / "cron"
        if store.is_symlink() or (store.exists() and not store.is_dir()):
            return []
        if store.is_dir() and any(entry.is_symlink() for entry in store.iterdir()):
            return []
    except (OSError, RuntimeError):
        return []
    return [("doctor", home)]


def current_store_allowed() -> bool:
    """Guard direct calls as well as the supervised scheduler path."""
    if not is_doctor():
        return True
    found = homes()
    if not found:
        return False
    from cron.jobs import _current_cron_store
    from hermes_constants import get_hermes_home
    home = found[0][1]
    return get_hermes_home() == home and _current_cron_store().cron_dir == home / "cron"
