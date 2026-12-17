"""Per-job model routing knobs (sibling of ``cron/jobs.py``): ``fallback_providers`` and ``delegation``.

``fallback_providers`` is the job's OWN fallback chain, same shape as the global key
(``[{provider, model, base_url?}, ...]``). The scheduler hands it to
``hermes_cli.fallback_config.scoped_fallback_chain`` as ``declared``, so it governs both
credential resolution and the mid-run provider ladder: absent / ``null`` keeps today's rule
(pinned job → no chain, unpinned → the global chain), ``[]`` disables fallback, a list is the chain.

``delegation`` routes the ``delegate_task`` children spawned INSIDE the job's run:
``{provider?, model?, base_url?, reasoning_effort?, fallback_providers?}`` (at least one of
provider/model/base_url). It replaces the route keys of the global ``delegation`` section for that
run only (``agent.subagents.config.delegation_config_for``); a child's chain is the override's own
``fallback_providers`` (a pinned owner never borrows another chain).

Both are written through the CLI/tool lane as a mapping/list or a JSON string; ``""`` clears.
Entries never carry a credential: jobs.json is not a secret store, and a stored key paired with an
arbitrary ``base_url`` is the exfiltration shape ``_validate_cron_base_url`` exists to refuse, so
every ``base_url`` here passes that same check (at write time and again before each run).
"""
from __future__ import annotations

import json
from typing import Any, Optional

FALLBACK_KEY = "fallback_providers"
DELEGATION_KEY = "delegation"
_ENTRY_KEYS = frozenset({"provider", "model", "base_url"})
_DELEGATION_KEYS = frozenset({"provider", "model", "base_url", "reasoning_effort", FALLBACK_KEY})


def _parse(value: Any, field: str) -> Any:
    """A JSON string (CLI/tool lane) becomes its value; ``""`` means clear (None)."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field} must be JSON ({exc.msg} at char {exc.pos}).") from exc


def _text(mapping: dict, key: str, where: str) -> Optional[str]:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{where}.{key} must be a string.")
    return value.strip() or None


def _checked_base_url(provider: Optional[str], base_url: str, where: str) -> str:
    from cron.job_args import _validate_cron_base_url
    base_url = base_url.rstrip("/")
    if err := _validate_cron_base_url(provider, base_url):
        raise ValueError(f"{where}: {err}")
    return base_url


def _reject_unknown(mapping: dict, allowed: frozenset, where: str, hint: str) -> None:
    if unknown := sorted(str(k) for k in set(mapping) - allowed):
        raise ValueError(f"{where}: unsupported key(s) {', '.join(unknown)}; {hint}")


def _normalize_entry(entry: Any, where: str) -> dict[str, str]:
    if not isinstance(entry, dict):
        raise ValueError(f"{where} must be a {{provider, model}} mapping.")
    _reject_unknown(entry, _ENTRY_KEYS, where, "an entry carries provider, model and an optional base_url "
                    "(credentials stay in the provider's own config).")
    provider, model = _text(entry, "provider", where), _text(entry, "model", where)
    if not provider or not model:
        raise ValueError(f"{where} needs a non-empty 'provider' and 'model'.")
    normalized = {"provider": provider, "model": model}
    if base_url := _text(entry, "base_url", where):
        normalized["base_url"] = _checked_base_url(provider, base_url, where)
    return normalized


def normalize_fallback_providers(value: Any, field: str = FALLBACK_KEY) -> Optional[list[dict[str, str]]]:
    """``None`` (absent: default rule), ``[]`` (fallback disabled) or the normalized chain. A lone
    mapping is a one-entry chain, as in the global key. Raises ValueError on anything unusable."""
    value = _parse(value, field)
    if value is None:
        return None
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of {{provider, model}} entries (or [] to disable fallback).")
    return [_normalize_entry(entry, f"{field}[{index}]") for index, entry in enumerate(value)]


def normalize_delegation(value: Any) -> Optional[dict[str, Any]]:
    """``None`` (absent / cleared) or the normalized per-job delegation route."""
    value = _parse(value, DELEGATION_KEY)
    if value is None or value == {}:
        return None
    if not isinstance(value, dict):
        raise ValueError("delegation must be a mapping like {\"provider\": ..., \"model\": ...}.")
    _reject_unknown(value, _DELEGATION_KEYS, DELEGATION_KEY,
                    f"allowed: {', '.join(sorted(_DELEGATION_KEYS))} (credentials stay in the provider's own config).")
    route: dict[str, Any] = {k: v for k in ("provider", "model", "base_url") if (v := _text(value, k, DELEGATION_KEY))}
    if not route:
        raise ValueError("delegation needs at least a provider, model or base_url.")
    if "base_url" in route:
        route["base_url"] = _checked_base_url(route.get("provider"), route["base_url"], "delegation.base_url")
    effort = value.get("reasoning_effort")
    if effort not in (None, ""):
        from hermes_constants import parse_reasoning_effort
        if parse_reasoning_effort(effort) is None:
            raise ValueError(f"delegation.reasoning_effort {effort!r} is not a known reasoning level.")
        route["reasoning_effort"] = effort
    chain = normalize_fallback_providers(value.get(FALLBACK_KEY), f"{DELEGATION_KEY}.{FALLBACK_KEY}")
    if chain is not None:
        route[FALLBACK_KEY] = chain
    return route


def job_routing(job: dict) -> tuple[Optional[list[dict[str, str]]], Optional[dict[str, Any]]]:
    """``(fallback_providers, delegation)`` of a stored job, re-validated before a run: a hand-edited
    store reaches the scheduler without passing ``update_job``. Raises RuntimeError naming the field."""
    try:
        return (normalize_fallback_providers(job.get(FALLBACK_KEY)),
                normalize_delegation(job.get(DELEGATION_KEY)))
    except ValueError as exc:
        raise RuntimeError(f"Job '{job.get('id')}': refusing to run with an unusable routing field: {exc}") from exc
