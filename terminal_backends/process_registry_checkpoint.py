"""Running-process checkpoint persistence and PID-safe recovery."""

import json
import logging
import os
import time
from typing import Any, Optional

from agent.redact import redact_sensitive_text
from gateway.systemd_scope import _stop_systemd_unit

logger = logging.getLogger("terminal_backends.process_registry")


class ProcessCheckpointMixin:
    def _detached_host_fate(self, pid: Optional[int], expected_start: Optional[int]) -> str:
        """Subclass supplies the live PID decision. See ProcessRegistry."""
        raise NotImplementedError

    # ----- Checkpoint (crash recovery) -----

    def _write_checkpoint(self, extra_entries: Optional[list[dict[str, Any]]] = None) -> bool:
        """Write running process metadata to the checkpoint file atomically."""
        from terminal_backends.process_registry import _checkpoint_path, _CHECKPOINT_FIELDS
        from hermes_cli.active_sessions import _FileLock
        from terminal_backends.hosted_scope import hosted_scope
        from utils import atomic_json_write

        # A hosted caller only changes its own agent's records, which are never persisted here, so
        # it has no host change to write: it neither takes the lock nor rewrites this host's file.
        if hosted_scope() is not None:
            return True
        from agent.runtime_session_store import is_worker_process
        # Every interpreter on the home writes this file; ``hermes update --force`` sweeps only what
        # the gateway it killed owns (update_cmd_force_stop): a managed worker's jobs are its owner's.
        owner_pid = os.getppid() if is_worker_process() else os.getpid()  # windows-footgun: ok — getppid exists on Windows
        try:
            with self._lock:
                entries = []
                for s in self._running.values():
                    # A hosted agent's process is not this host's to persist: its record (command,
                    # cwd, owner) stays in memory, whoever triggers the write (scoped or not).
                    if s.exited or s.sandbox_key:
                        continue
                    # Backfill the start time so recovery can detect PID recycling
                    # even for sessions spawned before this field existed.
                    if s.host_start_time is None and s.pid_scope == "host" and s.pid:
                        s.host_start_time = self._safe_host_start_time(s.pid)
                    entry = {"session_id": s.id, **{f: getattr(s, f) for f in _CHECKPOINT_FIELDS}}
                    # Redact inline credentials before persisting (~/.hermes/processes.json).
                    # Recovery uses command only for display (adoption re-validates the
                    # PID, never re-runs it), so masking is lossless.
                    # See #77484.
                    entry["command"] = redact_sensitive_text(s.command, code_file=True)
                    entry["owner_task_id"] = s.owner_task_id or s.task_id
                    entry["owner_pid"] = owner_pid
                    entries.append(entry)
                if extra_entries:
                    tracked_ids = {item.get("session_id") for item in entries}
                    entries.extend(item for item in extra_entries if item.get("session_id") not in tracked_ids)
                tracked_ids = {item.get("session_id") for item in entries}
                entries.extend(
                    item for sid, item in self._pending_terminal_entries.items()
                    if sid not in tracked_ids
                    and not item.get("terminal_event", {}).get("sandbox_key"))
                known = {*self._running, *self._finished}
                path = _checkpoint_path()
                # Every interpreter of the profile (owner, each managed worker) rewrites this file
                # from its own table; retain foreign handoffs under the cross-process lock. Keeping
                # the registry lock through replacement also prevents an older local snapshot from
                # overwriting a newer accepted-notification disposition.
                with _FileLock(path.with_name(path.name + ".lock")):
                    entries.extend(self._foreign_handoffs(path, known))
                    atomic_json_write(path, entries)
            return True
        except Exception as e:
            logger.debug("Failed to write checkpoint file: %s", e, exc_info=True)
            return False

    def _foreign_handoffs(self, path, known) -> list[dict[str, Any]]:
        """On-disk worker handoffs this registry never tracked whose log still decides an outcome:
        the process is alive (same start time) or its recorded exit is waiting to be read."""
        from pathlib import Path
        from terminal_backends.process_registry_output_log import _exit_path, adoptable_log
        try:
            on_disk = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return []
        return [entry for entry in on_disk if isinstance(entry, dict) and entry.get("session_id") not in known
                and (log := adoptable_log(entry.get("output_log"))) and Path(log).exists()
                and (_exit_path(log).exists() or self._detached_host_fate(
                    entry.get("pid"), entry.get("host_start_time")) == "running")]

    def recover_from_checkpoint(self) -> int:
        """On gateway startup, probe PIDs from the checkpoint file; returns how many
        were recovered as detached sessions."""
        from terminal_backends.process_registry import (
            ProcessSession, _CHECKPOINT_FIELDS, _checkpoint_path,
            _CHECKPOINT_DEFAULTS, _WATCHER_ROUTE_KEYS,
        )
        from terminal_backends.process_registry_output_log import adoptable_log

        # This host adopts what a crashed predecessor left running, so the jobs it starts must
        # survive its own crash for the next one: they stay out of the owner-death supervisor.
        self._jobs_outlive_host = True
        checkpoint_path = _checkpoint_path()
        if not checkpoint_path.exists():
            return 0
        try:
            entries = json.loads(checkpoint_path.read_text(encoding="utf-8-sig"))
        except Exception:
            return 0
        recovered = 0
        unresolved_scope_entries: list[dict[str, Any]] = []
        for entry in entries:
            terminal_event = entry.get("terminal_event")
            if isinstance(terminal_event, dict):
                sid = str(terminal_event.get("session_id") or entry.get("session_id") or "")
                if sid:
                    with self._lock:
                        self._pending_terminal_entries[sid] = entry
                    delivery_terminal = bool(terminal_event.get("delivery_terminal"))
                    if not delivery_terminal:
                        self.completion_queue.put(dict(terminal_event, restored=True))
                    session = ProcessSession(
                        id=sid, command=terminal_event.get("command", "unknown"),
                        task_id=terminal_event.get("task_id", ""),
                        owner_task_id=terminal_event.get("owner_task_id", ""),
                        session_key=terminal_event.get("session_key", ""),
                        sandbox_key=terminal_event.get("sandbox_key", ""),
                        pid=entry.get("pid"), host_start_time=entry.get("host_start_time"),
                        pid_scope=entry.get("pid_scope", "host"),
                        started_at=terminal_event.get("started_at") or time.time(), detached=True,
                        **{f"watcher_{key}": entry.get(f"watcher_{key}", "") for key in _WATCHER_ROUTE_KEYS},
                        watcher_interval=max(float(entry.get("watcher_interval") or 1), .05),
                        parent_session_id=entry.get("parent_session_id", ""), notify_on_complete=True)
                    session.exited = True
                    session.exit_code = terminal_event.get("exit_code", -1)
                    session.completion_reason = terminal_event.get("completion_reason", "interrupted_unknown")
                    session.termination_source = terminal_event.get("termination_source", "")
                    session.output_buffer = terminal_event.get("output", "")
                    with self._lock:
                        self._finished[sid] = session
                    if not delivery_terminal:
                        self.pending_watchers.append({
                            "session_id": sid, "check_interval": session.watcher_interval,
                            "session_key": session.session_key,
                            **{key: getattr(session, f"watcher_{key}") for key in _WATCHER_ROUTE_KEYS},
                            "notify_on_complete": True,
                            "parent_session_id": session.parent_session_id})
                continue
            pid, pid_scope = entry.get("pid"), entry.get("pid_scope", "host")
            if not pid:
                continue
            # The registry is process-global, so every profile's checkpoint carries every live
            # process; a multiplexer recovering several homes must adopt each session once.
            with self._lock:
                already_tracked = entry.get("session_id") in self._running
            if already_tracked:
                continue
            if pid_scope != "host" and not entry.get("notify_on_complete"):
                logger.info(
                    "Skipping recovery for non-host process: %s (pid=%s, scope=%s)",
                    entry.get("command", "unknown")[:60], pid, pid_scope)
                continue
            # Alive and still ours: re-attach. A start-time probe that cannot
            # be read is not proof the PID was reused — dropping it would leave
            # a live child unsupervised, and marking it exited would invent a
            # completion. A positive mismatch means the number was recycled:
            # do not adopt it and do not signal it.
            # Sandbox/container PID namespaces are not comparable to host PIDs.
            # A host probe could inspect or signal an unrelated process with the
            # same integer, so retain an unknown durable outcome instead.
            fate = (
                self._detached_host_fate(pid, entry.get("host_start_time"))
                if pid_scope == "host" else "unknown"
            )
            # A worker spawn's output log and recorded exit outlive both the spawner and the PID,
            # so its reader decides the outcome (a recycled PID is never signalled: fate != running).
            log = adoptable_log(entry.get("output_log"))
            if log:
                fate = "running"
            if fate == "reused":
                logger.info(
                    "Not recovering session %s: pid %d is alive but its "
                    "start time no longer matches — PID was recycled onto "
                    "an unrelated process; refusing to adopt or signal it.",
                    entry.get("session_id", "?"), pid)
                continue
            if fate != "running":
                systemd_unit = entry.get("systemd_unit", "")
                if systemd_unit and not _stop_systemd_unit(systemd_unit):
                    logger.warning(
                        "Could not reap persisted scope %s for dead wrapper pid %s; "
                        "retaining checkpoint entry for the next startup",
                        systemd_unit, pid)
                    unresolved_scope_entries.append(entry)
                if entry.get("notify_on_complete"):
                    event = {
                        "type": "completion", "session_id": entry.get("session_id", "unknown"),
                        "session_key": entry.get("session_key", ""), "task_id": entry.get("task_id", ""),
                        "owner_task_id": entry.get("owner_task_id", entry.get("task_id", "")),
                        "command": entry.get("command", "unknown"), "exit_code": -1,
                        "completion_reason": "interrupted_unknown", "termination_source": "gateway_restart",
                        "output": "Process identity or outcome could not be recovered after restart; no exit status is known.",
                        "started_at": entry.get("started_at"), "restored": True}
                    pending = dict(entry, terminal_event=event)
                    with self._lock:
                        self._pending_terminal_entries[event["session_id"]] = pending
                    self.completion_queue.put(event)
                    fields = {f: entry.get(f, _CHECKPOINT_DEFAULTS[f]) for f in _CHECKPOINT_FIELDS}
                    fields.update(
                        command=event["command"], owner_task_id=event["owner_task_id"],
                        started_at=entry.get("started_at", time.time()), notify_on_complete=True)
                    session = ProcessSession(id=event["session_id"], detached=True, **fields)
                    session.exited, session.exit_code = True, -1
                    session.completion_reason, session.termination_source = "interrupted_unknown", "gateway_restart"
                    session.output_buffer = event["output"]
                    with self._lock:
                        self._finished[session.id] = session
                    self.pending_watchers.append({
                        "session_id": session.id, "check_interval": max(session.watcher_interval, .05),
                        "session_key": session.session_key,
                        **{key: getattr(session, f"watcher_{key}") for key in _WATCHER_ROUTE_KEYS},
                        "notify_on_complete": True, "parent_session_id": session.parent_session_id})
                continue
            fields = {f: entry.get(f, _CHECKPOINT_DEFAULTS[f]) for f in _CHECKPOINT_FIELDS}
            fields.update(
                command=entry.get("command", "unknown"),
                owner_task_id=entry.get("owner_task_id", "") or entry.get("task_id", ""),
                started_at=entry.get("started_at", time.time()), sandbox_key=entry.get("sandbox_key", ""))
            # detached: no Popen handle, but can report status + kill; a worker spawn's output log
            # (and recorded exit) outlives its spawner, so tail it from the start.
            fields["output_log"] = log
            session = ProcessSession(id=entry["session_id"], detached=True, **fields)
            if session.output_log:
                self._track_started(session, self._log_reader_loop, f"proc-log-reader-{session.id}")
            else:
                with self._lock:
                    self._running[session.id] = session
            recovered += 1
            logger.info("Recovered detached process: %s (pid=%d)", session.command[:60], pid)
            # Re-enqueue watcher so gateway can resume notifications
            if session.watcher_interval > 0:
                self.pending_watchers.append({
                    "session_id": session.id,
                    "check_interval": session.watcher_interval,
                    "session_key": session.session_key,
                    **{key: getattr(session, f"watcher_{key}") for key in _WATCHER_ROUTE_KEYS},
                    "notify_on_complete": session.notify_on_complete,
                    "parent_session_id": session.parent_session_id,
                })
        self._write_checkpoint(extra_entries=unresolved_scope_entries)
        return recovered
