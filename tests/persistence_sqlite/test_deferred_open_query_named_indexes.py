"""Carried deferred startup must never leave an index missing that a query names with INDEXED BY.

A query that names a missing index fails ("no such index: ..."), so a deferred open of a new store,
and of an existing store that an upgrade gave a new query-named index, builds those at open. Large
existing stores keep the rest of the deferral (index builds wait for post-readiness maintenance).
"""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path

import pytest

from hermes_state import SessionDB
from persistence.sqlite import _schema as sqlite_schema
from persistence.sqlite.conversation._store.uid_rows import UID_INDEX

REPO = Path(__file__).resolve().parents[2]


def _indexes(path: Path) -> set[str]:
    with sqlite3.connect(path) as conn:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}


def _exercise_query_named_paths(db: SessionDB) -> None:
    """Store calls whose SQL names query-named indexes (messages, display page, insights scan)."""
    db.create_session("s1", "discord")
    db.append_message("s1", "user", "hello")
    db.append_message("s1", "assistant", "calling", tool_calls=[{"id": "c1", "type": "function",
                      "function": {"name": "skill_view", "arguments": "{}"}}])
    assert [m["content"] for m in db.get_messages("s1")][:1] == ["hello"]
    db.get_messages_as_conversation("s1")
    from agent.insights import InsightsEngine
    InsightsEngine(db).generate(days=30)


def test_query_named_index_set_matches_every_indexed_by_in_the_source():
    """Every ``INDEXED BY <name>`` outside tests is either guarded (the UID index) or in the set the
    deferred open builds, and every name in the set has DDL to build it from."""
    names: set[str] = set()
    constants = {"UID_INDEX": UID_INDEX}
    for path in REPO.rglob("*.py"):
        rel = path.relative_to(REPO).as_posix()
        if rel.startswith(("tests/", ".venv/", "venv/")) or "/site-packages/" in rel:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"INDEXED BY (\{(?:self\.|cls\.)?)?(\w+)\}?", text):
            if m.group(1):
                value = re.search(rf"^\s*{m.group(2)}\s*=\s*\"(\w+)\"", text, re.MULTILINE)
                names.add(constants.get(m.group(2)) or (value and value.group(1)) or m.group(2))
            elif m.group(2).startswith("idx_"):
                names.add(m.group(2))
    assert names, "scan found no INDEXED BY usages"
    assert names - {UID_INDEX} <= sqlite_schema.QUERY_NAMED_INDEXES, names - sqlite_schema.QUERY_NAMED_INDEXES
    ddl = sqlite_schema._index_ddl_by_name()
    assert sqlite_schema.QUERY_NAMED_INDEXES <= set(ddl)


def test_new_store_opened_deferred_has_every_query_named_index_before_its_first_query(tmp_path):
    path = tmp_path / "state.db"
    db = SessionDB(path, defer_fts_initialization=True)
    try:
        assert sqlite_schema.QUERY_NAMED_INDEXES <= _indexes(path)
        assert UID_INDEX in _indexes(path)  # empty store: upstream builds it at once
        with sqlite3.connect(path) as conn:
            assert conn.execute("SELECT version FROM schema_version").fetchone() is not None
        assert db.state_db_maintenance_pending is True  # FTS still waits for maintenance
        _exercise_query_named_paths(db)
        assert db.run_deferred_startup_maintenance(threading.Event()) is True
        assert db._fts_enabled is True
    finally:
        db.close()


def _existing_store(path: Path) -> None:
    db = SessionDB(path)
    db.create_session("old", "cli")
    db.append_message("old", "user", "history")
    db.close()


@pytest.mark.parametrize("dropped", sorted(sqlite_schema.QUERY_NAMED_INDEXES))
def test_existing_store_missing_a_query_named_index_rebuilds_it_at_deferred_open(tmp_path, dropped):
    """An upgrade that adds a query-named index: the first deferred open must build it."""
    path = tmp_path / "state.db"
    _existing_store(path)
    with sqlite3.connect(path) as conn:
        conn.execute(f"DROP INDEX {dropped}")
    db = SessionDB(path, defer_fts_initialization=True)
    try:
        assert db.state_db_maintenance_pending is True
        assert dropped in _indexes(path)
        _exercise_query_named_paths(db)
    finally:
        db.close()


def test_existing_large_store_keeps_other_index_builds_deferred(tmp_path, monkeypatch):
    """A missing index on a large table, not named by any query, waits for maintenance; the
    four indexes this upgrade adds on small runtime tables are built at open."""
    path = tmp_path / "state.db"
    _existing_store(path)
    new_runtime = {"idx_session_admissions_open", "idx_session_admissions_steering",
                   "idx_session_admissions_request", "idx_worker_executions_open"}
    assert not new_runtime & sqlite_schema.QUERY_NAMED_INDEXES
    with sqlite3.connect(path) as conn:
        for name in [*new_runtime, "idx_messages_active_null", UID_INDEX]:
            conn.execute(f"DROP INDEX IF EXISTS {name}")
    monkeypatch.setattr(sqlite_schema, "_table_is_small", lambda cursor, table: table != "messages")
    db = SessionDB(path, defer_fts_initialization=True)
    try:
        assert db.state_db_maintenance_pending is True
        present = _indexes(path)
        assert new_runtime <= present
        assert "idx_messages_active_null" not in present  # large table: still deferred
        assert UID_INDEX not in present  # upstream's housekeeping builds it; queries check first
        _exercise_query_named_paths(db)
        assert db.run_deferred_startup_maintenance(threading.Event()) is True
        assert "idx_messages_active_null" in _indexes(path)
    finally:
        db.close()
