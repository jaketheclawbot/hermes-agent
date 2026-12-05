"""Trusted plugin decision at the last reversible point of a text response."""

from __future__ import annotations

import json
import logging
from typing import Any

from agent.message_metadata import append_message

logger = logging.getLogger(__name__)

_FLAG = "_pre_stop_completion_scaffold"
_MAX_NUDGE_CHARS = 4_000


def _desktop_is_parked(
    messages: list[dict[str, Any]], current_turn_user_idx: int | None,
) -> bool:
    """Whether this turn durably parked a desktop request for later host resumption."""
    if not isinstance(current_turn_user_idx, int) or isinstance(current_turn_user_idx, bool):
        return False
    start = max(0, current_turn_user_idx)
    for message in messages[max(0, start):]:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            value = json.loads(content)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and (
            value.get("code") == "desktop_parked" or value.get("status") == "desktop_parked"
        ):
            return True
    return False


def continue_before_stop(
    agent: Any, messages: list[dict[str, Any]], final_msg: dict[str, Any],
    response_text: str, *, turn_id: str, api_call_count: int,
) -> bool:
    """Append a reversible assistant/user pair when a trusted plugin vetoes completion.

    The caller invokes this before transform, publication, persistence and delivery. Invalid,
    empty, raising or interrupted decisions fail open to normal completion. The outer loop's
    existing iteration/runtime budgets remain authoritative.
    """
    # A prior continuation may have led to tool calls, so its pair is no longer at the
    # tail. Remove every marked row only after the provider has consumed it and before a
    # new completion can be accepted or another pair appended.
    strip_scaffolding(messages)
    current_turn_user_idx = getattr(agent, "_persist_user_message_idx", None)
    if getattr(agent, "_interrupt_requested", False) or _desktop_is_parked(
        messages, current_turn_user_idx,
    ):
        return False
    try:
        from hermes_cli.lifecycle import invoke_trusted_hook

        results = invoke_trusted_hook(
            "pre_stop_completion",
            response_text=response_text,
            session_id=str(getattr(agent, "session_id", "") or ""),
            turn_id=turn_id,
            api_call_count=api_call_count,
            max_iterations=int(getattr(agent, "max_iterations", 0) or 0),
            platform=str(getattr(agent, "platform", "") or ""),
            model=str(getattr(agent, "model", "") or ""),
        )
    except Exception:
        logger.warning("pre_stop_completion dispatch failed; finishing normally", exc_info=True)
        return False
    if not isinstance(results, list):
        return False
    decision = next((
        item for item in results
        if isinstance(item, dict)
        and item.get("action") == "continue"
        and isinstance(item.get("message"), str)
        and item["message"].strip()
        and len(item["message"]) <= _MAX_NUDGE_CHARS
    ), None)
    if decision is None:
        return False
    nudge = decision["message"]

    proposal = dict(final_msg)
    proposal[_FLAG] = True
    append_message(messages, proposal)
    append_message(messages, {"role": "user", "content": nudge.strip(), _FLAG: True})
    agent._session_messages = messages
    return True


def strip_scaffolding(messages: list[dict[str, Any]]) -> None:
    """Remove continuation rows after the provider consumed them, before persistence."""
    messages[:] = [
        message for message in messages
        if not (isinstance(message, dict) and message.get(_FLAG))
    ]
