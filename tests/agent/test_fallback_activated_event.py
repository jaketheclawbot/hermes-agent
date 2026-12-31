"""The FALLBACK_ACTIVATED log line: one greppable INFO record on the agent logger (``run_agent``, so
it lands in agent.log) each time an agent ACTUALLY switches onto a fallback route. An external
watcher parses it, so this file pins the exact format:

    FALLBACK_ACTIVATED owner=<main|cron:<job_id>|delegate> from=<provider>/<model> to=<provider>/<model> reason=<class>

Every value is one whitespace-free token; the provider is everything before the first ``/`` (models
may contain ``/``). Emitted from the mid-run ladder (``try_activate_fallback``), the init-time walk,
and the resolution-time walkers (cron, gateway/oneshot, TUI).
"""

import logging
import re
from unittest.mock import MagicMock, patch

import pytest

from agent.error_classifier import FailoverReason
from hermes_cli.auth import AuthError
from hermes_cli.fallback_config import FALLBACK_ROUTE_OWNER, log_fallback_activated

# The documented contract for the external watcher.
EVENT_RE = re.compile(
    r"^FALLBACK_ACTIVATED owner=(?P<owner>main|cron:\S+|delegate) "
    r"from=(?P<from_provider>[^/\s]+)/(?P<from_model>\S+) "
    r"to=(?P<to_provider>[^/\s]+)/(?P<to_model>\S+) reason=(?P<reason>\S+)$")


def _events(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.name == "run_agent" and r.levelno == logging.INFO and r.getMessage().startswith("FALLBACK_ACTIVATED")]


def test_exact_format(caplog):
    with caplog.at_level(logging.INFO, logger="run_agent"):
        log_fallback_activated(owner="cron:a1b2c3", from_provider="openai-codex", from_model="gpt-5.6-sol",
                               to_provider="openrouter", to_model="z-ai/glm-5.2", reason=FailoverReason.rate_limit)
        log_fallback_activated(owner="main", from_provider=None, from_model="", to_provider="deepseek",
                               to_model="deepseek chat", reason=AuthError("No credentials stored"))
    assert _events(caplog) == [
        "FALLBACK_ACTIVATED owner=cron:a1b2c3 from=openai-codex/gpt-5.6-sol to=openrouter/z-ai/glm-5.2 reason=rate_limit",
        "FALLBACK_ACTIVATED owner=main from=-/- to=deepseek/deepseek_chat reason=AuthError",
    ]
    parsed = EVENT_RE.match(_events(caplog)[0]).groupdict()
    assert parsed == {"owner": "cron:a1b2c3", "from_provider": "openai-codex", "from_model": "gpt-5.6-sol",
                      "to_provider": "openrouter", "to_model": "z-ai/glm-5.2", "reason": "rate_limit"}


def _agent(**extra):
    from run_agent import AIAgent
    with patch("tools.schemas.get_tool_definitions", return_value=[]), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI"):
        return AIAgent(api_key="primary-test-key", base_url="https://primary.example/v1", model="primary-model",
                       provider="custom", quiet_mode=True, skip_context_files=True, skip_memory=True,
                       fallback_model=[{"provider": "deepseek", "model": "deepseek-chat"}], **extra)


def _switch(agent, caplog):
    client = MagicMock(base_url="https://fallback.example/v1", api_key="fallback-test-key")
    with caplog.at_level(logging.INFO, logger="run_agent"), \
         patch("agent.auxiliary_client.resolve_provider_client", return_value=(client, "deepseek-chat")), \
         patch("hermes_cli.model_normalize.normalize_model_for_provider", side_effect=lambda m, _p: m):
        assert agent._try_activate_fallback(FailoverReason.server_error) is True
    return _events(caplog)


@pytest.mark.parametrize(("extra", "owner_token", "owner"), [
    ({}, None, "main"),
    ({}, "cron:nightly-42", "cron:nightly-42"),                 # bound by the cron run scope
    ({"platform": "subagent"}, "cron:nightly-42", "delegate"),  # a child inside a cron run is still a delegate
])
def test_mid_run_switch_emits_one_event_naming_its_owner(caplog, extra, owner_token, owner):
    token = FALLBACK_ROUTE_OWNER.set(owner_token) if owner_token else None
    try:
        events = _switch(_agent(**extra), caplog)
    finally:
        if token is not None:
            FALLBACK_ROUTE_OWNER.reset(token)
    assert events == [f"FALLBACK_ACTIVATED owner={owner} from=custom/primary-model to=deepseek/deepseek-chat "
                      "reason=server_error"]


def test_cron_resolution_time_switch_names_the_job(caplog):
    from cron.scheduler import _CronJobConfig, _resolve_job_runtime

    jc = _CronJobConfig(cfg={"fallback_providers": [{"provider": "openrouter", "model": "z-ai/glm-5.2"}]},
                        model="gpt-5.6-sol", model_cfg={"provider": "openai-codex"}, cron_default_provider="")

    def resolve(**kwargs):
        if kwargs.get("requested") == "openrouter":
            return {"provider": "openrouter", "api_key": "k", "base_url": "https://or.example/v1"}
        raise AuthError("No Codex credentials stored")

    with caplog.at_level(logging.INFO, logger="run_agent"), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve):
        _resolve_job_runtime({"id": "nightly-42", "prompt": "hi"}, "nightly-42", jc)
    assert _events(caplog) == ["FALLBACK_ACTIVATED owner=cron:nightly-42 from=openai-codex/gpt-5.6-sol "
                               "to=openrouter/z-ai/glm-5.2 reason=AuthError"]


def test_pinned_job_that_cannot_fall_back_emits_nothing(caplog):
    from cron.scheduler import _CronJobConfig, _resolve_job_runtime

    jc = _CronJobConfig(cfg={"fallback_providers": [{"provider": "openrouter", "model": "z-ai/glm-5.2"}]},
                        model="grok-4.5", model_cfg={}, cron_default_provider="")
    with caplog.at_level(logging.INFO, logger="run_agent"), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=AuthError("nope")):
        with pytest.raises(RuntimeError):
            _resolve_job_runtime({"id": "pinned", "provider": "xai-oauth", "model": "grok-4.5"}, "pinned", jc)
    assert _events(caplog) == []


def test_gateway_resolution_time_switch_is_owned_by_main(caplog):
    from hermes_cli.runtime_provider import resolve_runtime_with_fallback

    def resolve(**kwargs):
        if kwargs.get("requested") == "openrouter":
            # upstream runtime_has_credentials needs a key of at least 4 characters
            return {"provider": "openrouter", "api_key": "k-test-openrouter", "base_url": "https://or.example/v1"}
        raise AuthError("No Codex credentials stored")

    with caplog.at_level(logging.INFO, logger="run_agent"), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve):
        _runtime, entry = resolve_runtime_with_fallback(
            {"fallback_providers": [{"provider": "openrouter", "model": "z-ai/glm-5.2"}]},
            requested="openai-codex", target_model="gpt-5.6-sol")
    assert entry["provider"] == "openrouter"
    assert _events(caplog) == ["FALLBACK_ACTIVATED owner=main from=openai-codex/gpt-5.6-sol "
                               "to=openrouter/z-ai/glm-5.2 reason=AuthError"]
