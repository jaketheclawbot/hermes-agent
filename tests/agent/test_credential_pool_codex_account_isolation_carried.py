"""Jake carried guarantee, proven on upstream's principal rule: two DIFFERENT Codex accounts never
adopt or overwrite each other's tokens, and an unknown owner fails closed.

The carried branch blocked every ``manual:device_code`` row from the auth.json singleton. Upstream
now lets a row follow the singleton only when both tokens name the same (chatgpt_account_id,
member) principal. These tests pin the isolation side of that rule with fake JWTs (unsigned, no
real credential) and a stubbed refresh endpoint; nothing leaves the process.
"""
from __future__ import annotations

import base64
import json
import time

import pytest

import hermes_cli.auth as auth_mod
from agent.credential_pool import load_pool


def _seg(obj):
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()


def _jwt(account, user, exp, *, user_claim=True):
    auth = {"chatgpt_account_id": account, **({"chatgpt_user_id": user} if user_claim else {})}
    payload = {"exp": int(exp), "sub": user, "https://api.openai.com/auth": auth}
    return f"{_seg({'alg': 'none'})}.{_seg(payload)}.sig"


def _iso(ts):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _write(home, singleton, manual, *, singleton_stamp, manual_stamp):
    home.mkdir(parents=True, exist_ok=True)
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "openai-codex",
        "providers": {"openai-codex": {"tokens": singleton, "last_refresh": singleton_stamp, "auth_mode": "chatgpt"}},
        "credential_pool": {"openai-codex": [
            {"id": "seeded", "label": "device_code", "auth_type": "oauth", "priority": 0,
             "source": "device_code", **singleton, "last_refresh": singleton_stamp},
            {"id": "manual", "label": "second", "auth_type": "oauth", "priority": 1,
             "source": "manual:device_code", **manual, "last_refresh": manual_stamp},
        ]},
    }), encoding="utf-8")


def _disk(home):
    return json.loads((home / "auth.json").read_text(encoding="utf-8"))


def _row(home, rid):
    return next(e for e in _disk(home)["credential_pool"]["openai-codex"] if e["id"] == rid)


NOW = time.time()
A = _jwt("acct-A", "user-A", NOW + 8 * 3600)
OPAQUE = "opaque-access-token-without-claims"

DIFFERENT_OWNERS = {
    "other_account_other_user": _jwt("acct-B", "user-B", NOW + 8 * 3600),
    "same_account_other_member": _jwt("acct-A", "user-B", NOW + 8 * 3600),
    "same_user_other_workspace": _jwt("acct-B", "user-A", NOW + 8 * 3600),
    "manual_owner_unknown": OPAQUE,
    "manual_claims_without_account": f"{_seg({'alg': 'none'})}.{_seg({'sub': 'user-A'})}.sig",
}


@pytest.mark.parametrize("manual_at", DIFFERENT_OWNERS.values(), ids=DIFFERENT_OWNERS.keys())
def test_a_different_or_unknown_account_never_adopts_a_newer_singleton(home, manual_at):
    """Even a singleton re-authenticated AFTER the row (the case an alias must follow) is never
    adopted by a row whose principal differs or cannot be read."""
    _write(home, {"access_token": A, "refresh_token": "rt-A"},
           {"access_token": manual_at, "refresh_token": "rt-M"},
           singleton_stamp=_iso(NOW + 5), manual_stamp=_iso(NOW - 3600))
    pool = load_pool("openai-codex")
    row = next(e for e in pool.entries() if e.id == "manual")
    synced = pool._sync_entry_from_auth_store(row)
    assert (synced.access_token, synced.refresh_token) == (manual_at, "rt-M")
    assert (_row(home, "manual")["access_token"], _row(home, "manual")["refresh_token"]) == (manual_at, "rt-M")


def test_an_unknown_singleton_owner_is_never_adopted_by_a_known_account(home):
    b = DIFFERENT_OWNERS["other_account_other_user"]
    _write(home, {"access_token": OPAQUE, "refresh_token": "rt-opaque"},
           {"access_token": b, "refresh_token": "rt-B"},
           singleton_stamp=_iso(NOW + 5), manual_stamp=_iso(NOW - 3600))
    pool = load_pool("openai-codex")
    synced = pool._sync_entry_from_auth_store(next(e for e in pool.entries() if e.id == "manual"))
    assert (synced.access_token, synced.refresh_token) == (b, "rt-B")


def _stub_refresh(monkeypatch, minted, minted_rt, posted):
    def fake(access_token, refresh_token):
        posted.append(refresh_token)
        return {"access_token": minted, "refresh_token": minted_rt, "last_refresh": _iso(time.time())}
    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", fake)


def test_refreshing_the_other_account_never_writes_the_singleton(home, monkeypatch):
    b_old = _jwt("acct-B", "user-B", NOW + 30)
    _write(home, {"access_token": A, "refresh_token": "rt-A"}, {"access_token": b_old, "refresh_token": "rt-B"},
           singleton_stamp=_iso(NOW - 3600), manual_stamp=_iso(NOW - 7200))
    b_new, posted = _jwt("acct-B", "user-B", NOW + 9 * 3600), []
    _stub_refresh(monkeypatch, b_new, "rt-B2", posted)
    pool = load_pool("openai-codex")
    assert pool._refresh_entry(next(e for e in pool.entries() if e.id == "manual"), force=True) is not None
    assert posted == ["rt-B"]  # its own grant, never the singleton's
    disk = _disk(home)
    assert disk["providers"]["openai-codex"]["tokens"] == {"access_token": A, "refresh_token": "rt-A"}
    assert (_row(home, "seeded")["access_token"], _row(home, "seeded")["refresh_token"]) == (A, "rt-A")
    assert (_row(home, "manual")["access_token"], _row(home, "manual")["refresh_token"]) == (b_new, "rt-B2")


def test_refreshing_the_singleton_never_writes_the_other_account(home, monkeypatch):
    a_old = _jwt("acct-A", "user-A", NOW + 30)
    b = DIFFERENT_OWNERS["other_account_other_user"]
    _write(home, {"access_token": a_old, "refresh_token": "rt-A"}, {"access_token": b, "refresh_token": "rt-B"},
           singleton_stamp=_iso(NOW - 3600), manual_stamp=_iso(NOW - 7200))
    a_new, posted = _jwt("acct-A", "user-A", NOW + 9 * 3600), []
    _stub_refresh(monkeypatch, a_new, "rt-A2", posted)
    pool = load_pool("openai-codex")
    assert pool._refresh_entry(next(e for e in pool.entries() if e.id == "seeded"), force=True) is not None
    assert posted == ["rt-A"]
    assert (_row(home, "manual")["access_token"], _row(home, "manual")["refresh_token"]) == (b, "rt-B")
    # and a later sync of B still keeps B
    pool = load_pool("openai-codex")
    synced = pool._sync_entry_from_auth_store(next(e for e in pool.entries() if e.id == "manual"))
    assert (synced.access_token, synced.refresh_token) == (b, "rt-B")


def test_a_dead_grant_on_the_other_account_leaves_the_singleton_alone(home, monkeypatch):
    b_old = _jwt("acct-B", "user-B", NOW + 30)
    _write(home, {"access_token": A, "refresh_token": "rt-A"}, {"access_token": b_old, "refresh_token": "rt-B"},
           singleton_stamp=_iso(NOW - 3600), manual_stamp=_iso(NOW - 7200))

    def dead(access_token, refresh_token):
        raise auth_mod.AuthError("refresh_token_reused", provider="openai-codex", code="refresh_token_reused",
                                 relogin_required=True)
    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", dead)
    pool = load_pool("openai-codex")
    pool._refresh_entry(next(e for e in pool.entries() if e.id == "manual"), force=True)
    disk = _disk(home)
    assert disk["providers"]["openai-codex"]["tokens"] == {"access_token": A, "refresh_token": "rt-A"}
    assert (_row(home, "seeded")["access_token"], _row(home, "seeded")["refresh_token"]) == (A, "rt-A")
