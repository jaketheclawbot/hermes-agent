"""Carried (Jake): an exhausted or token-less ChatGPT/Codex primary falls back, per call, to the
configured Claude route for delegate_task and for auxiliary tasks (vision), and the next call tries
Codex again, so a reopened quota is used again with no switch to undo.

Fakes only: unsigned JWTs, a fake usage endpoint, a fake Anthropic key; nothing leaves the process.
"""
from __future__ import annotations

import base64
import json
import logging
import time

import pytest

import hermes_cli.auth_codex as auth_codex

FAKE_ANTHROPIC = "sk-ant-api03-" + "f" * 40
CLAUDE = {"provider": "anthropic", "model": "claude-sonnet-5-5"}


def _seg(obj):
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()


def _jwt(exp):
    claims = {"exp": int(exp), "sub": "u", "https://api.openai.com/auth": {"chatgpt_account_id": "acct", "chatgpt_user_id": "u"}}
    return f"{_seg({'alg': 'none'})}.{_seg(claims)}.sig"


class _Usage:
    """Fake Codex usage endpoint; ``used`` is the worst window's used_percent."""

    def __init__(self):
        self.used, self.gets = 100.0, 0

    def client(self, **_kw):
        usage = self

        class _Resp:
            status_code = 200

            def json(self):
                return {"rate_limit": {"primary_window": {"used_percent": usage.used}}}

        class _Client:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get(self, *a, **k):
                usage.gets += 1
                return _Resp()

            def post(self, *a, **k):
                raise AssertionError("no refresh POST expected")
        return _Client()


def _write_store(home, state):
    now = time.time()
    rows = []
    if state != "missing":
        row = {"id": "r1", "label": "device_code", "auth_type": "oauth", "priority": 0, "source": "device_code",
               "access_token": _jwt(now + 8 * 3600), "refresh_token": "rt-fake"}
        if state == "exhausted":
            row.update(last_status="exhausted", last_status_at=now - 60, last_error_code=429,
                       last_error_reason="usage_limit_reached", last_error_message="usage limit",
                       last_error_reset_at=now + 5 * 86400)
        rows.append(row)
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {"openai-codex": rows}}))


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_ANTHROPIC)
    usage = _Usage()
    monkeypatch.setattr(auth_codex, "_codex_http_client", usage.client)
    from hermes_cli import auth as auth_mod
    auth_mod._codex_quota_probe_cache.clear()

    def configure(*, delegation_fb=(CLAUDE,), vision_fb=(CLAUDE,), state="exhausted"):
        _write_store(home, state)
        (home / "config.yaml").write_text(json.dumps({
            "model": {"provider": "openai-codex", "default": "gpt-main"},
            "delegation": {"provider": "openai-codex", "model": "gpt-child", "fallback_providers": list(delegation_fb)},
            "auxiliary": {"vision": {"provider": "openai-codex", "model": "gpt-vision", "fallback_chain": list(vision_fb)}},
        }))
    return type("Env", (), {"home": home, "usage": usage, "configure": staticmethod(configure),
                            "probe_interval_elapsed": staticmethod(auth_mod._codex_quota_probe_cache.clear)})


def _delegation_bundle():
    from hermes_cli.config import load_config
    from agent.subagents.config import _resolve_delegation_credentials
    return _resolve_delegation_credentials(dict(load_config()["delegation"]), None)


def _vision_route():
    from agent import auxiliary_client as aux
    route = aux._resolve_call_client(
        "vision", provider="openai-codex", model="gpt-vision", base_url=None, api_key=None,
        resolved_provider="openai-codex", resolved_model="gpt-vision", resolved_base_url=None,
        resolved_api_key=None, resolved_api_mode=None, main_runtime=None, async_mode=False)
    return route[2], route[1]


# ---- delegate_task ------------------------------------------------------------------------------

@pytest.mark.parametrize("state", ["exhausted", "missing"])
def test_delegation_falls_back_to_claude(env, state, caplog):
    env.configure(state=state)
    with caplog.at_level(logging.INFO, logger="run_agent"):
        bundle = _delegation_bundle()
    assert (bundle["provider"], bundle["model"]) == ("anthropic", "claude-sonnet-5-5")
    assert "FALLBACK_ACTIVATED" in caplog.text and "to=anthropic/claude-sonnet-5-5" in caplog.text


def test_delegation_returns_to_codex_on_the_next_call_once_quota_reopens(env):
    env.configure(state="exhausted")
    assert _delegation_bundle()["provider"] == "anthropic"
    env.usage.used = 12.0  # the window reopened early, before the recorded reset
    env.probe_interval_elapsed()  # the 5-minute probe throttle has passed
    assert _delegation_bundle()["provider"] == "openai-codex"


def test_delegation_probe_is_throttled_within_the_interval(env):
    env.configure(state="exhausted")
    _delegation_bundle()
    first = env.usage.gets
    assert first >= 1  # a first resolve runs the early-reopen probe
    _delegation_bundle()
    assert env.usage.gets == first


def test_delegation_without_fallback_is_a_clear_failure(env):
    env.configure(state="exhausted", delegation_fb=())
    with pytest.raises(ValueError, match="Cannot resolve delegation provider 'openai-codex'.*quota exhausted"):
        _delegation_bundle()


def test_delegation_fallback_also_unavailable_reports_the_primary(env, monkeypatch):
    env.configure(state="exhausted")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    import agent.anthropic_credentials as ac
    monkeypatch.setattr(ac, "resolve_anthropic_token", lambda **k: None)
    with pytest.raises(ValueError, match="quota exhausted"):
        _delegation_bundle()


def test_delegation_unknown_provider_is_not_rerouted(env):
    env.configure(state="exhausted")
    from agent.subagents.config import _resolve_delegation_credentials
    with pytest.raises(ValueError, match="no-such-provider"):
        _resolve_delegation_credentials({"provider": "no-such-provider", "model": "m",
                                         "fallback_providers": [CLAUDE]}, None)


# ---- auxiliary vision ---------------------------------------------------------------------------

@pytest.mark.parametrize("state", ["exhausted", "missing"])
def test_vision_uses_its_fallback_chain(env, state, caplog):
    env.configure(state=state)
    with caplog.at_level(logging.INFO):
        label, model = _vision_route()
    assert label == "fallback_chain[0](anthropic)" and model == "claude-sonnet-5-5"
    assert "FALLBACK_ACTIVATED owner=aux:vision from=openai-codex/gpt-vision to=anthropic/claude-sonnet-5-5" in caplog.text


def test_vision_returns_to_codex_on_the_next_call_once_quota_reopens(env):
    env.configure(state="exhausted")
    assert _vision_route()[0].startswith("fallback_chain")
    env.usage.used = 12.0
    env.probe_interval_elapsed()
    assert _vision_route() == ("openai-codex", "gpt-vision")


def test_vision_without_fallback_chain_is_a_clear_failure(env, monkeypatch):
    env.configure(state="exhausted", vision_fb=())
    from agent import auxiliary_client as aux
    monkeypatch.setattr(aux, "resolve_vision_provider_client",
                        lambda provider=None, **k: (provider, None, None))  # no auto backend either
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        _vision_route()


def test_vision_fallback_also_unavailable_fails_clearly(env, monkeypatch):
    env.configure(state="exhausted")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    from agent import auxiliary_client as aux
    monkeypatch.setattr(aux, "_resolve_fallback_entry", lambda entry: (None, None))
    monkeypatch.setattr(aux, "resolve_vision_provider_client",
                        lambda provider=None, **k: (provider, None, None))
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        _vision_route()


# ---- early-reopen probe on a FIRST resolve (new session, cron run, subagent) ---------------------

def test_first_resolve_in_a_fresh_process_probes_and_uses_a_reopened_quota(env):
    """The pool row says exhausted for 5 more days; the usage endpoint says quota is available."""
    env.configure(state="exhausted")
    env.usage.used = 12.0
    from hermes_cli.runtime_provider import resolve_runtime_provider
    runtime = resolve_runtime_provider(requested="openai-codex")
    assert runtime["provider"] == "openai-codex" and env.usage.gets == 1
    rows = json.loads((env.home / "auth.json").read_text())["credential_pool"]["openai-codex"]
    assert rows[0].get("last_status") != "exhausted"


def test_expired_token_without_refresh_grant_cannot_prove_reopening(env):
    """A copy whose refresh token was stripped holds only an expired access token: the probe cannot
    get a real answer with it, so the cooldown stands. A fixture effect, not a missing probe."""
    env.configure(state="exhausted")
    env.usage.used = 12.0
    store = json.loads((env.home / "auth.json").read_text())
    row = store["credential_pool"]["openai-codex"][0]
    row["access_token"] = _jwt(time.time() - 60)
    row.pop("refresh_token")
    (env.home / "auth.json").write_text(json.dumps(store))
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider
    with pytest.raises(AuthError):
        resolve_runtime_provider(requested="openai-codex")
