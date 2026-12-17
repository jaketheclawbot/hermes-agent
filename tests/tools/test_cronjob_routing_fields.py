"""``fallback_providers`` / ``delegation`` through the operator lanes: the ``cronjob`` tool's update
action (programmatic / CLI lane — like ``model``/``reasoning_effort``, absent from the model-facing
schema: models don't pick models) and ``hermes cron edit --fallback-providers/--delegation``.
JSON strings are accepted, ``""`` clears, ``"[]"`` disables the job's fallback."""

import argparse
import json
import re

import pytest

from cron.jobs import create_job, get_job
from hermes_cli.cron import cron_command
from hermes_cli.subcommands.cron import build_cron_parser
from tools.cronjob_tools import CRONJOB_SCHEMA, cronjob

CHAIN = [{"provider": "openrouter", "model": "z-ai/glm-5.2"}]
ROUTE = {"provider": "anthropic", "model": "claude-sonnet-5", "reasoning_effort": "low",
         "fallback_providers": [{"provider": "deepseek", "model": "deepseek-chat"}]}


@pytest.fixture(autouse=True)
def cron_store(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")


def _edit(*argv):
    parser = argparse.ArgumentParser(prog="hermes")
    build_cron_parser(parser.add_subparsers(dest="command"), cmd_cron=cron_command)
    return cron_command(parser.parse_args(["cron", "edit", *argv]))


def test_tool_update_sets_and_clears_both_fields():
    job = create_job(prompt="nightly", schedule="every 1h")
    result = json.loads(cronjob(action="update", job_id=job["id"],
                                fallback_providers=json.dumps(CHAIN), delegation=ROUTE))
    assert result["success"] is True, result
    stored = get_job(job["id"])
    assert stored["fallback_providers"] == CHAIN
    assert stored["delegation"] == ROUTE

    assert json.loads(cronjob(action="update", job_id=job["id"], fallback_providers=[]))["success"] is True
    assert get_job(job["id"])["fallback_providers"] == []

    result = json.loads(cronjob(action="update", job_id=job["id"], fallback_providers="", delegation=""))
    assert result["success"] is True, result
    assert get_job(job["id"]).get("fallback_providers") is None
    assert get_job(job["id"]).get("delegation") is None


def test_tool_update_reports_an_invalid_value_without_storing_it():
    job = create_job(prompt="nightly", schedule="every 1h")
    result = json.loads(cronjob(action="update", job_id=job["id"],
                                delegation='{"provider": "anthropic", "api_key": "sk-x"}'))
    assert result["success"] is False
    assert "api_key" in result["error"]
    assert "delegation" not in get_job(job["id"])


def test_routing_fields_stay_off_the_model_facing_schema():
    assert not {"fallback_providers", "delegation"} & set(CRONJOB_SCHEMA["parameters"]["properties"])


def test_tool_and_cli_create_store_both_fields(capsys):
    created = json.loads(cronjob(action="create", prompt="a", schedule="every 1h", name="tool",
                                 fallback_providers=CHAIN, delegation=json.dumps(ROUTE)))
    assert created["success"] is True, created
    assert (get_job(created["job_id"])["fallback_providers"], get_job(created["job_id"])["delegation"]) == (CHAIN, ROUTE)

    parser = argparse.ArgumentParser(prog="hermes")
    build_cron_parser(parser.add_subparsers(dest="command"), cmd_cron=cron_command)
    assert cron_command(parser.parse_args(["cron", "create", "every 1h", "b", "--name", "cli",
                                           "--fallback-providers", "[]", "--delegation", json.dumps(ROUTE)])) == 0
    job_id = re.search(r"Created job: ([0-9a-f]+)", capsys.readouterr().out).group(1)
    assert (get_job(job_id)["fallback_providers"], get_job(job_id)["delegation"]) == ([], ROUTE)

    plain = json.loads(cronjob(action="create", prompt="c", schedule="every 1h", name="plain"))
    assert "fallback_providers" not in get_job(plain["job_id"]) and "delegation" not in get_job(plain["job_id"])


def test_cli_edit_sets_and_clears_both_fields(capsys):
    job = create_job(prompt="nightly", schedule="every 1h")
    assert _edit(job["id"], "--fallback-providers", json.dumps(CHAIN), "--delegation", json.dumps(ROUTE)) == 0
    stored = get_job(job["id"])
    assert (stored["fallback_providers"], stored["delegation"]) == (CHAIN, ROUTE)
    assert "Updated job" in capsys.readouterr().out

    assert _edit(job["id"], "--fallback-providers", "[]") == 0
    assert get_job(job["id"])["fallback_providers"] == []
    assert get_job(job["id"])["delegation"] == ROUTE  # an unrelated edit leaves the other field alone

    assert _edit(job["id"], "--fallback-providers", "", "--delegation", "") == 0
    cleared = get_job(job["id"])
    assert cleared.get("fallback_providers") is None and cleared.get("delegation") is None


def test_cli_edit_rejects_malformed_json(capsys):
    job = create_job(prompt="nightly", schedule="every 1h")
    assert _edit(job["id"], "--fallback-providers", "[{oops") != 0
    assert "fallback_providers must be JSON" in capsys.readouterr().out
    assert "fallback_providers" not in get_job(job["id"])
