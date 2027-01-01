"""Carried per-job routing (cron/job_routing.py) under upstream's one-shot re-runs (cron/oneshot_retry.py).

A re-run parked for a one-time job must run on the job's OWN route (fallback_providers, delegation), and
a run its per-job fallback answered is not "provider unreachable", so it is never re-run.
"""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from cron import unreachable_retry
from cron.jobs import claim_dispatch, create_job, get_due_jobs, get_job, mark_job_run

CHAIN = [{"provider": "anthropic", "model": "claude-sonnet-5-5"}]
DELEGATION = {"provider": "anthropic", "model": "claude-sonnet-5-5"}


@pytest.fixture
def clock(monkeypatch):
    now = [datetime.now(UTC)]
    for module in ("cron.jobs", "cron.unreachable_retry"):
        monkeypatch.setattr(f"{module}._hermes_now", lambda: now[0])
    return now


def test_parked_rerun_keeps_the_jobs_own_route(clock):
    job = create_job("remind me", (clock[0] + timedelta(seconds=30)).isoformat(), catch_up=True,
                     fallback_providers=CHAIN, delegation=DELEGATION)
    clock[0] += timedelta(seconds=31)
    assert [j["id"] for j in get_due_jobs()] == [job["id"]]
    assert claim_dispatch(job["id"])
    assert mark_job_run(job["id"], success=False, error="HTTP 503", model_unreachable=True)
    parked = get_job(job["id"])
    assert parked["oneshot_retry"]["attempt"] == 1 and parked["state"] != "completed"
    assert parked["fallback_providers"] == CHAIN and parked["delegation"] == DELEGATION
    clock[0] += timedelta(seconds=unreachable_retry.RETRY_DELAYS_SECONDS[0] + 1)
    due = get_due_jobs()
    assert [j["id"] for j in due] == [job["id"]]
    assert due[0]["fallback_providers"] == CHAIN and due[0]["delegation"] == DELEGATION


def test_a_run_the_per_job_fallback_answered_is_not_unreachable():
    """The primary was down, the job's fallback completed a model call: not a re-run case."""
    exc = RuntimeError("Connection error")
    answered = SimpleNamespace(session_api_calls=1)
    assert unreachable_retry.is_model_unreachable_failure(exc, answered) is False
    job = {"schedule": {"kind": "once"}, "fallback_providers": CHAIN}
    assert unreachable_retry.flag_transient_retry_failure(job, exc, answered) is None
    assert "_model_unreachable" not in job
