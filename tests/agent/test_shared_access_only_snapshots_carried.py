"""Jake carried guarantee: a shared access-only credential (HERMES_SHARED_CODEX_SNAPSHOT /
HERMES_SHARED_ANTHROPIC_SNAPSHOT, read by a ``key_cmd`` helper) is never refreshed or written back.

The profiles that borrow Jake's logins (Saitama) name custom providers whose ``key_cmd`` prints an
access token from a snapshot that carries no refresh material. These tests build that exact
shape with fake tokens and a fake helper, drive the real runtime resolver, the real AIAgent and
the real 401 recovery, and trip on every OAuth refresh or credential write path.
"""
from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

import pytest

HELPER = """
import json, os, sys
from pathlib import Path
snap = Path(os.environ[sys.argv[1]])
data = json.loads(snap.read_text())
if any(k in data for k in ("refresh_token", "refreshToken")):
    sys.exit("refresh material forbidden")
print(data["access_token"])
"""


def _jwt(account):
    seg = lambda o: base64.urlsafe_b64encode(json.dumps(o).encode()).rstrip(b"=").decode()
    payload = {"exp": int(time.time()) + 3600, "sub": "user-shared",
               "https://api.openai.com/auth": {"chatgpt_account_id": account, "chatgpt_user_id": "user-shared"}}
    return f"{seg({'alg': 'none'})}.{seg(payload)}.sig"


CASES = {
    "codex": ("HERMES_SHARED_CODEX_SNAPSHOT", "jake-shared-codex", "https://chatgpt.com/backend-api/codex",
              "codex_responses", "openai-codex", _jwt("acct-shared")),
    "anthropic": ("HERMES_SHARED_ANTHROPIC_SNAPSHOT", "jake-shared-anthropic", "https://api.anthropic.com",
                  "anthropic_messages", "anthropic", "sk-ant-oat01-" + "f" * 40),
}


@pytest.fixture(params=sorted(CASES))
def shared(request, tmp_path, monkeypatch):
    env, name, base_url, transport, catalog, token = CASES[request.param]
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    snap = tmp_path / "shared" / "access.json"
    snap.parent.mkdir()
    snap.write_text(json.dumps({"access_token": token, "expires_at_ms": int(time.time() * 1000) + 3_600_000}))
    monkeypatch.setenv(env, str(snap))
    helper = tmp_path / "helper.py"
    helper.write_text(HELPER)
    (home / "config.yaml").write_text(json.dumps({
        "model": {"provider": name, "default": "test-model"},
        "providers": {name: {"base_url": base_url, "transport": transport, "catalog_provider": catalog,
                             "discover_models": False, "key_cmd": f"{sys.executable} {helper} {env}"}},
    }))
    # Tripwires: every OAuth refresh or credential write a 401 could reach.
    import hermes_cli.auth as auth_mod
    import agent.anthropic_credentials as ac

    def trip(*a, **k):
        raise AssertionError("shared access-only credential reached a refresh/write path")
    for mod, attr in ((auth_mod, "refresh_codex_oauth_pure"), (auth_mod, "_refresh_codex_auth_tokens"),
                      (auth_mod, "_save_codex_tokens"), (ac, "refresh_anthropic_oauth_pure"),
                      (ac, "_refresh_oauth_token"), (ac, "_write_claude_code_credentials"),
                      (ac, "refresh_anthropic_token_for_failed_key")):
        if hasattr(mod, attr):
            monkeypatch.setattr(mod, attr, trip)
    before = (snap.read_bytes(), snap.stat().st_mtime_ns)
    yield dict(name=name, token=token, snap=snap, home=home, before=before, base_url=base_url, transport=transport)
    assert (snap.read_bytes(), snap.stat().st_mtime_ns) == before  # never written back
    assert not any(f.name.startswith("refresh") for f in snap.parent.iterdir())


def _no_token_on_disk(home: Path, token: str):
    for path in home.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".yaml", ".lock", ""}:
            assert token not in path.read_text(errors="ignore"), path


def test_runtime_is_a_key_cmd_custom_route_not_an_oauth_provider(shared):
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from agent.credential_pool import load_pool

    rt = resolve_runtime_provider(requested=shared["name"])
    assert rt["provider"] == "custom" and rt["api_mode"] == shared["transport"]
    assert callable(rt["api_key"]) and rt["api_key"]() == shared["token"]
    assert not load_pool(shared["name"]).entries()
    _no_token_on_disk(shared["home"], shared["token"])


def test_a_401_never_refreshes_or_writes_the_shared_credential(shared):
    from types import SimpleNamespace

    from agent.credential_auth_recovery import refresh_after_401
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent

    rt = resolve_runtime_provider(requested=shared["name"])
    agent = AIAgent(model="test-model", provider=rt["provider"], base_url=rt["base_url"], api_key=rt["api_key"],
                    api_mode=rt["api_mode"], quiet_mode=True, skip_context_files=True, skip_memory=True)
    retry = SimpleNamespace(codex_auth_retry_attempted=False, vertex_auth_retry_attempted=False,
                            nous_auth_retry_attempted=False, provider_auth_refresh_attempted=False,
                            anthropic_auth_retry_attempted=False)
    outcome = refresh_after_401(agent, RuntimeError("401 unauthorized"), retry, 401)
    assert outcome.refreshed is False
    assert agent._credential_pool is None or not agent._credential_pool.entries()
    _no_token_on_disk(shared["home"], shared["token"])
