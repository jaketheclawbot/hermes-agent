"""A cron job's ``delegation`` route reaches the subagents its run spawns, and nothing else.

The scheduler binds the job's normalized ``delegation`` on the run's agent as
``_delegation_route_override``; ``agent.subagents.config.delegation_config_for`` swaps it in for
the route keys of the global ``delegation`` section (whole-route, never field by field), so the
child's provider/model/reasoning come from the job and its fallback chain is the override's own
``fallback_providers`` (a pinned owner never borrows the parent's or the global chain). An
interactive parent carries no override and reads the global section unchanged.
"""

import json
from unittest.mock import MagicMock, patch

from agent.subagents.config import delegation_config_for
from agent.subagents.spawn import delegate_task
from tests.tools.test_delegate import _make_mock_parent

GLOBAL = {"max_iterations": 7, "provider": "openrouter", "model": "global-model",
          "fallback_providers": [{"provider": "openrouter", "model": "global-fallback"}]}
PARENT_CHAIN = [{"provider": "nous", "model": "parent-fallback"}]
OVERRIDE = {"provider": "anthropic", "model": "claude-sonnet-5", "reasoning_effort": "low",
            "fallback_providers": [{"provider": "deepseek", "model": "deepseek-chat"}]}


def _runtime(**kwargs):
    provider = kwargs.get("requested")
    return {"provider": provider, "base_url": f"https://{provider}.example/v1", "api_key": f"k-{provider}",
            "api_mode": "chat_completions"}


def _spawn(parent, cfg=GLOBAL):
    with patch("agent.subagents.config._load_config", return_value=dict(cfg)), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=_runtime) as resolve, \
         patch("run_agent.AIAgent") as agent_cls:
        child = MagicMock()
        child.run_conversation.return_value = {"final_response": "done", "completed": True, "api_calls": 1}
        agent_cls.return_value = child
        result = json.loads(delegate_task(goal="route me", parent_agent=parent))
    return result, agent_cls.call_args.kwargs, child, resolve


def _parent(override=None):
    parent = _make_mock_parent(depth=0)
    parent._fallback_chain = list(PARENT_CHAIN)
    if override is not None:
        parent._delegation_route_override = override
    return parent


def test_cron_override_routes_the_child_and_owns_its_fallback_chain():
    result, kwargs, child, resolve = _spawn(_parent(OVERRIDE))
    assert result["results"][0]["status"] == "completed", result
    assert (kwargs["provider"], kwargs["model"]) == ("anthropic", "claude-sonnet-5")
    assert (kwargs["base_url"], kwargs["api_key"]) == ("https://anthropic.example/v1", "k-anthropic")
    assert kwargs["fallback_model"] == OVERRIDE["fallback_providers"]
    assert kwargs["reasoning_config"] == {"enabled": True, "effort": "low"}
    assert {c.kwargs.get("requested") for c in resolve.call_args_list} == {"anthropic"}  # never the global route
    # The whole delegation tree keeps the job's route: an orchestrator child delegates on it too.
    # AIAgent is mocked, so bind the identity its __init__ would bind (upstream stamps the parent ref there).
    from agent.child_identity import bind_child_identity
    bind_child_identity(child, kwargs["child_identity"])
    with patch("agent.subagents.config._load_config", return_value=dict(GLOBAL)):
        assert delegation_config_for(child)["provider"] == "anthropic"


def test_cron_override_without_a_chain_gives_the_pinned_child_none():
    route = {"provider": "anthropic", "model": "claude-sonnet-5"}
    _result, kwargs, _child, _resolve = _spawn(_parent(route))
    assert kwargs["provider"] == "anthropic"
    assert kwargs["fallback_model"] is None  # neither the global delegation chain nor the parent's


def test_interactive_parent_without_override_uses_global_delegation_route():
    _result, kwargs, _child, _resolve = _spawn(_parent())  # MagicMock attribute, not a dict: no override
    assert (kwargs["provider"], kwargs["model"]) == ("openrouter", "global-model")
    assert kwargs["fallback_model"] == GLOBAL["fallback_providers"]


def test_override_replaces_the_whole_route_and_keeps_non_route_knobs():
    cfg = {**GLOBAL, "base_url": "https://global.example/v1", "api_key": "sk-global", "api_mode": "codex_responses",
           "request_overrides": {"x": 1}, "max_concurrent_children": 3}
    parent = MagicMock(_delegation_route_override={"model": "only-model"})
    with patch("agent.subagents.config._load_config", return_value=cfg):
        merged = delegation_config_for(parent)
        assert delegation_config_for(MagicMock()) is cfg  # no dict override: the section itself
        assert delegation_config_for(None) is cfg
    assert merged == {"max_iterations": 7, "max_concurrent_children": 3, "model": "only-model"}
