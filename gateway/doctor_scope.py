"""Mac Doctor's gateway has one scheduling home, independent of routing.

Capture process identity before the first tick. A routed turn, a registry
rescan or a missing directory must never promote Doctor to host scheduler.
"""
from pathlib import Path

from hermes_constants import get_default_hermes_root, get_routing_process_hermes_home

_LAUNCH = Path(get_routing_process_hermes_home())
_HOME = get_default_hermes_root(home=_LAUNCH) / "profiles" / "doctor"


def _doctor_path(path: Path) -> bool:
    return path.name.casefold() == "doctor" and path.parent.name.casefold() == "profiles"


def _restricted() -> bool:
    if _doctor_path(_LAUNCH):
        return True
    try:
        return _doctor_path(_LAUNCH.resolve())
    except (OSError, RuntimeError):
        return True  # unresolved launch identity cannot claim host scheduling


IS_DOCTOR = _restricted()


def homes() -> list[tuple[str, Path]]:
    """Return a singleton or nothing. Never substitute the ambient home."""
    if not IS_DOCTOR or _LAUNCH != _HOME or not _HOME.is_absolute():
        return []
    try:
        if Path(get_routing_process_hermes_home()) != _HOME:
            return []
        if _HOME.resolve(strict=True) != _HOME or not _HOME.is_dir():
            return []
        store = _HOME / "cron"
        if store.is_symlink() or (store.exists() and not store.is_dir()):
            return []
        if store.is_dir() and any(entry.is_symlink() for entry in store.iterdir()):
            return []
    except (OSError, RuntimeError):
        return []
    return [("doctor", _HOME)]


def current_store_allowed() -> bool:
    """Guard direct calls as well as the supervised scheduler path."""
    if not IS_DOCTOR:
        return True
    from cron.jobs import _current_cron_store
    from hermes_constants import get_hermes_home
    return bool(homes()) and get_hermes_home() == _HOME and (
        _current_cron_store().cron_dir == _HOME / "cron"
    )
