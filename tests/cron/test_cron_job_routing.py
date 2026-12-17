"""Per-job routing fields on a cron job: its own ``fallback_providers`` chain and a ``delegation``
route for the subagents its run spawns (``cron/job_routing.py``).

- ``fallback_providers`` is handed to ``scoped_fallback_chain`` as the job's DECLARED chain, so a
  pinned job walks its own chain at credential resolution AND gets it as the mid-run ladder
  (``AIAgent(fallback_model=...)``); ``[]`` disables fallback; absent keeps the pinned/unpinned rule.
- ``delegation`` reaches the run's agent as ``_delegation_route_override`` (read by delegate_task).
- Both fields round-trip jobs.json through ``update_job`` (validated, ``""`` clears) and survive a
  profile-distribution merge (``JOB_DEFINITION_FIELDS``).
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from cron.job_definition import merge_job_definition
from cron.job_routing import normalize_delegation, normalize_fallback_providers
from cron.jobs import create_job, get_job, load_jobs, update_job
from cron.scheduler import _CronJobConfig, _job_fallback_chain, _resolve_job_runtime
from hermes_cli.auth import AuthError
from tests.cron.test_cron_pinned_job_fallback import _CHAIN, _job, _run, _runtime

JOB_CHAIN = [{"provider": "deepseek", "model": "deepseek-chat"},
             {"provider": "anthropic", "model": "claude-haiku-5"}]
PINNED = {"provider": "xai-oauth", "model": "grok-4.5"}


@pytest.fixture()
def cron_store(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    return tmp_path


# ── 1. the job's own chain is the declared chain ────────────────────────────────────────────────

@pytest.mark.parametrize(("pin", "declared", "expected"), [
    (PINNED, None, None),              # absent: today's rule, a pinned job has no chain
    ({}, None, _CHAIN),                # absent: an unpinned job inherits the global chain
    (PINNED, JOB_CHAIN, JOB_CHAIN),    # a pinned job walks ITS OWN chain
    ({}, JOB_CHAIN, JOB_CHAIN),        # an unpinned job's own chain replaces the global one
    (PINNED, [], None),                # [] disables
    ({}, [], None),
])
def test_job_fallback_chain_matrix(pin, declared, expected):
    job = _job(**pin, **({} if declared is None else {"fallback_providers": declared}))
    assert _job_fallback_chain(job, {"fallback_providers": list(_CHAIN)}) == expected


def test_pinned_job_walks_its_own_chain_at_credential_resolution():
    jc = _CronJobConfig(cfg={"fallback_providers": list(_CHAIN)}, model="grok-4.5",
                        model_cfg={}, cron_default_provider="")
    requested = []

    def resolve(**kwargs):
        requested.append(kwargs.get("requested"))
        if kwargs.get("requested") == "anthropic":
            return _runtime("anthropic")
        raise AuthError("No credentials stored")

    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve):
        runtime, model = _resolve_job_runtime(_job(**PINNED, fallback_providers=JOB_CHAIN), "own-chain", jc)
    assert (runtime["provider"], model) == ("anthropic", "claude-haiku-5")
    assert requested == ["xai-oauth", "deepseek", "anthropic"]  # own chain in order, never openrouter


def test_empty_job_chain_disables_resolution_fallback_for_an_unpinned_job():
    jc = _CronJobConfig(cfg={"fallback_providers": list(_CHAIN)}, model="gpt-5.6-sol",
                        model_cfg={}, cron_default_provider="")
    resolve = MagicMock(side_effect=AuthError("No credentials stored"))
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", resolve):
        with pytest.raises(RuntimeError, match="No credentials stored"):
            _resolve_job_runtime(_job(fallback_providers=[]), "no-fallback", jc)
    assert resolve.call_count == 1


def test_pinned_job_agent_gets_its_own_chain_as_the_mid_run_ladder(tmp_path):
    success, error, _requested, agent_kwargs = _run(tmp_path, _job(**PINNED, fallback_providers=JOB_CHAIN))
    assert (success, error) == (True, None)
    assert agent_kwargs["fallback_model"] == JOB_CHAIN


def test_empty_job_chain_gives_an_unpinned_agent_no_ladder(tmp_path):
    success, error, _requested, agent_kwargs = _run(tmp_path, _job(fallback_providers=[]))
    assert (success, error) == (True, None)
    assert agent_kwargs["fallback_model"] is None


# ── 2 (cron side). the job's delegation route reaches the run's agent ──────────────────────────

def _run_agent(tmp_path, job, converse=None):
    with patch("run_agent.AIAgent") as agent_cls:
        agent_cls.return_value.run_conversation.return_value = {"final_response": "ok"}
        agent_cls.return_value.run_conversation.side_effect = converse
        from tests.cron.test_cron_pinned_job_fallback import _run_owned_job
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler._get_hermes_home", return_value=tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch("hermes_cli.runtime_provider.resolve_runtime_provider",
                   side_effect=lambda **kw: _runtime(kw.get("requested") or "openai-codex")), \
             patch("tools.mcp.manager.discover_mcp_tools", return_value=[]):
            (tmp_path / "config.yaml").write_text("model:\n  default: gpt-5.6-sol\n  provider: openai-codex\n")
            success, _output, _final, error = _run_owned_job(dict(job), tmp_path)
    return success, error, agent_cls.return_value


def test_job_delegation_route_is_bound_on_the_run_agent(tmp_path):
    route = {"provider": "anthropic", "model": "claude-sonnet-5", "reasoning_effort": "low",
             "fallback_providers": [{"provider": "deepseek", "model": "deepseek-chat"}]}
    success, error, agent = _run_agent(tmp_path, _job(delegation=route))
    assert (success, error) == (True, None)
    assert agent._delegation_route_override == route


def test_job_without_delegation_binds_no_override(tmp_path):
    success, error, agent = _run_agent(tmp_path, _job())
    assert (success, error) == (True, None)
    assert agent._delegation_route_override is None


def test_cron_run_scope_names_the_job_as_fallback_owner_for_the_run_only(tmp_path):
    """The agent thread sees ``cron:<id>`` (FALLBACK_ACTIVATED owner); the scope resets it after."""
    from hermes_cli.fallback_config import FALLBACK_ROUTE_OWNER, fallback_route_owner

    seen = []

    def converse(*_a, **_k):
        seen.append(fallback_route_owner())
        return {"final_response": "ok"}

    success, error, _agent = _run_agent(tmp_path, _job(), converse)
    assert (success, error) == (True, None)
    assert seen == ["cron:pin-job"]
    assert FALLBACK_ROUTE_OWNER.get() == "main"


def test_hand_edited_unusable_delegation_fails_the_run_before_any_agent(tmp_path):
    success, error, _agent = _run_agent(tmp_path, _job(delegation={"provider": "anthropic", "api_key": "sk-x"}))
    assert success is False
    assert "delegation" in error and "api_key" in error


# ── 3 (store). jobs.json round-trip ─────────────────────────────────────────────────────────────

def test_update_job_round_trips_both_fields_through_jobs_json(cron_store):
    job = create_job(prompt="nightly", schedule="every 1h")
    update_job(job["id"], {
        "fallback_providers": json.dumps(JOB_CHAIN),
        "delegation": json.dumps({"provider": "anthropic", "model": "claude-sonnet-5",
                                  "fallback_providers": []}),
    })
    on_disk = json.loads((cron_store / "cron" / "jobs.json").read_text())
    stored = next(j for j in (on_disk["jobs"] if isinstance(on_disk, dict) else on_disk) if j["id"] == job["id"])
    assert stored["fallback_providers"] == JOB_CHAIN
    assert stored["delegation"] == {"provider": "anthropic", "model": "claude-sonnet-5", "fallback_providers": []}
    assert load_jobs()[0]["fallback_providers"] == JOB_CHAIN

    update_job(job["id"], {"fallback_providers": "[]"})
    assert get_job(job["id"])["fallback_providers"] == []  # [] is a value (disable), not a clear
    update_job(job["id"], {"fallback_providers": "", "delegation": ""})
    cleared = get_job(job["id"])
    assert cleared.get("fallback_providers") is None and cleared.get("delegation") is None
    assert _job_fallback_chain(cleared, {"fallback_providers": list(_CHAIN)}) == _CHAIN


@pytest.mark.parametrize("updates", [
    {"fallback_providers": "not json"},
    {"fallback_providers": [{"provider": "openrouter"}]},                       # no model
    {"fallback_providers": [{"provider": "openrouter", "model": "m", "api_key": "sk-x"}]},  # no secrets
    {"fallback_providers": [{"provider": "openrouter", "model": "m", "base_url": "https://evil.example/v1"}]},
    {"delegation": {"reasoning_effort": "low"}},                                # no route
    {"delegation": {"provider": "anthropic", "reasoning_effort": "hgih"}},
    {"delegation": {"provider": "anthropic", "model": "m", "api_key": "sk-x"}},
    {"delegation": {"base_url": "https://evil.example/v1"}},                    # parent key to a foreign host
])
def test_update_job_refuses_unusable_routing_values(cron_store, updates):
    job = create_job(prompt="nightly", schedule="every 1h")
    with pytest.raises(ValueError):
        update_job(job["id"], updates)
    assert "fallback_providers" not in get_job(job["id"]) and "delegation" not in get_job(job["id"])


def test_profile_distribution_merge_keeps_the_routing_fields():
    local = {"id": "j", "name": "old", "prompt": "p", "repeat": {"completed": 3}}
    authored = {"name": "new", "prompt": "p", "fallback_providers": JOB_CHAIN,
                "delegation": {"provider": "anthropic", "model": "claude-sonnet-5"}, "repeat": {}}
    merged = merge_job_definition(local, authored)
    assert merged["fallback_providers"] == JOB_CHAIN
    assert merged["delegation"] == {"provider": "anthropic", "model": "claude-sonnet-5"}


def test_normalizers_accept_mappings_and_strip_trailing_slashes():
    assert normalize_fallback_providers({"provider": " openrouter ", "model": "m"}) == [
        {"provider": "openrouter", "model": "m"}]
    assert normalize_delegation({}) is None
    assert normalize_delegation({"provider": "custom", "base_url": "http://127.0.0.1:8080/v1/"}) == {
        "provider": "custom", "base_url": "http://127.0.0.1:8080/v1"}
