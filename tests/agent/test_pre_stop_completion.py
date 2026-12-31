"""Behavior contracts for a trusted plugin's pre-stop completion decision."""

import json

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.tool_dispatch_helpers import make_tool_result_message
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session


def _tool_call(index: int):
    return SimpleNamespace(
        id=f"receipt-{index}", type="function",
        function=SimpleNamespace(name="fixture_receipt", arguments="{}"),
    )


def _response(content: str = "", *, tool_call=None):
    calls = [tool_call] if tool_call is not None else None
    message = SimpleNamespace(content=content, tool_calls=calls)
    choice = SimpleNamespace(
        message=message, finish_reason="tool_calls" if calls else "stop")
    return SimpleNamespace(choices=[choice], model="fixture/model", usage=None)


@pytest.fixture
def loop_agent(monkeypatch):
    tools = [{
        "type": "function",
        "function": {
            "name": "fixture_receipt", "description": "synthetic receipt fixture",
            "parameters": {"type": "object", "properties": {}},
        },
    }]
    with (
        patch("tools.schemas.get_tool_definitions", return_value=tools),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="fixture-key", base_url="https://fixture.invalid/v1",
            model="fixture/model", quiet_mode=True, skip_context_files=True,
            skip_memory=True, max_iterations=20,
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "Synthetic fixture system prompt."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    monkeypatch.setattr(agent, "_persist_session", MagicMock())
    monkeypatch.setattr(agent, "_save_trajectory", MagicMock())
    monkeypatch.setattr(agent, "_cleanup_task_resources", MagicMock())
    return agent


def test_real_loop_continues_early_text_then_tools_to_five_and_delivers_one_final(
    loop_agent, monkeypatch,
):
    """The proposed 0/5 answer is scaffolding, not a finalized or delivered turn."""
    receipts = {"count": 0}
    decisions = []
    transformed = []

    def completion_decision(_hook_name, **kwargs):
        decisions.append((kwargs["response_text"], kwargs["session_id"], kwargs["turn_id"]))
        if receipts["count"] < 5:
            return [{
                "action": "continue",
                "message": (
                    "[SYNTHETIC COMPLETION CONTINUATION] Controller ledger is below five. "
                    "Continue with productive replacement work in this same execution."
                ),
            }]
        return []

    replies = [_response("Synthetic early report: 0/5.")]
    replies.extend(_response(tool_call=_tool_call(i)) for i in range(5))
    replies.append(_response("Synthetic final report: 5/5."))
    loop_agent.client.chat.completions.create.side_effect = replies

    def execute(message, messages, _task_id, api_call_count=0):
        call = message.tool_calls[0]
        receipts["count"] += 1
        messages.append(make_tool_result_message(
            "fixture_receipt", f'{{"count": {receipts["count"]}}}', call.id))

    monkeypatch.setattr(loop_agent, "_execute_tool_calls", execute)
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_trusted_hook", completion_decision, raising=False)
    monkeypatch.setattr(
        "agent.conversation_loop.held_stream_transforms", lambda: (lambda **_kwargs: None,))
    monkeypatch.setattr(
        "agent.turn_finalizer._run_held_transforms",
        lambda _callbacks, payload, _logger: transformed.append(payload["response_text"]) or None,
    )

    result = loop_agent.run_conversation("Submit five synthetic fixture receipts.")

    assert receipts["count"] == 5
    assert result["final_response"] == "Synthetic final report: 5/5."
    assert loop_agent.client.chat.completions.create.call_count == 7
    assert [item[0] for item in decisions] == [
        "Synthetic early report: 0/5.", "Synthetic final report: 5/5."]
    assert len({item[1:] for item in decisions}) == 1
    assert transformed == ["Synthetic final report: 5/5."]
    visible = [
        message.get("content") for message in result["messages"]
        if message.get("role") == "assistant" and message.get("content")
    ]
    assert "Synthetic early report: 0/5." not in visible
    assert all("SYNTHETIC COMPLETION CONTINUATION" not in str(m.get("content"))
               for m in result["messages"])


@pytest.mark.parametrize("decision", [None, {}, [], "continue", {"action": "continue"}])
def test_empty_or_malformed_decision_finishes_normally(loop_agent, monkeypatch, decision):
    loop_agent.client.chat.completions.create.return_value = _response("Synthetic normal final.")
    monkeypatch.setattr(
        "hermes_cli.lifecycle.invoke_trusted_hook",
        lambda *_args, **_kwargs: decision, raising=False)

    result = loop_agent.run_conversation("Synthetic fixture request.")

    assert result["final_response"] == "Synthetic normal final."
    assert loop_agent.client.chat.completions.create.call_count == 1


def test_plugin_exception_fails_open(loop_agent, monkeypatch):
    loop_agent.client.chat.completions.create.return_value = _response("Synthetic normal final.")

    def broken(*_args, **_kwargs):
        raise RuntimeError("synthetic plugin failure")

    monkeypatch.setattr("hermes_cli.lifecycle.invoke_trusted_hook", broken, raising=False)
    result = loop_agent.run_conversation("Synthetic fixture request.")

    assert result["final_response"] == "Synthetic normal final."
    assert loop_agent.client.chat.completions.create.call_count == 1


def test_provider_rejection_never_invokes_completion_hook(loop_agent, monkeypatch):
    loop_agent._api_max_retries = 1
    loop_agent.client.chat.completions.create.side_effect = RuntimeError(
        "synthetic provider rejection")
    called = MagicMock()
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_trusted_hook", called, raising=False)

    result = loop_agent.run_conversation("Synthetic fixture request.")

    called.assert_not_called()
    assert result["completed"] is False


def test_cancellation_does_not_revive_completion(loop_agent, monkeypatch):
    loop_agent.client.chat.completions.create.return_value = _response("Synthetic cancelled final.")
    loop_agent._interrupt_requested = True
    called = MagicMock(return_value=[{
        "action": "continue", "message": "[SYNTHETIC COMPLETION CONTINUATION] no",
    }])
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_trusted_hook", called, raising=False)

    result = loop_agent.run_conversation("Synthetic fixture request.")

    called.assert_not_called()
    assert result.get("interrupted") is True


def test_durable_desktop_park_does_not_revive_completion(loop_agent, monkeypatch):
    call = _tool_call(1)
    loop_agent.client.chat.completions.create.side_effect = [
        _response(tool_call=call), _response("Synthetic parked report."),
    ]

    def execute(message, messages, _task_id, api_call_count=0):
        messages.append(make_tool_result_message(
            "fixture_receipt", '{"code":"desktop_parked","parked":true}',
            message.tool_calls[0].id))

    loop_agent._execute_tool_calls = execute
    called = MagicMock(return_value=[{
        "action": "continue", "message": "[SYNTHETIC COMPLETION CONTINUATION] no",
    }])
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_trusted_hook", called, raising=False)

    result = loop_agent.run_conversation("Synthetic fixture request.")

    called.assert_not_called()
    assert result["final_response"] == "Synthetic parked report."


def test_historic_desktop_park_does_not_inhibit_resumed_turn(
    loop_agent, monkeypatch, tmp_path,
):
    """Only a park produced by the current durable turn suppresses completion."""
    from tools.computer_use import desktop_lease

    state = tmp_path / "desktop-lease.json"
    guard = tmp_path / "desktop-lease.guard"
    monkeypatch.setattr(desktop_lease, "_paths", lambda: (state, guard))
    assert desktop_lease.acquire_desktop("owner", now=100)["ok"] is True
    parked = desktop_lease.acquire_desktop("waiter", now=101, park=True)
    assert parked["code"] == "desktop_parked"
    assert desktop_lease.release_desktop("owner") is True
    ready = desktop_lease.claim_desktop_wait_events("gateway", now=102)[0]
    assert desktop_lease.complete_desktop_wait_event(
        ready["wait_id"], ready["claim_id"], delivered=True, now=103)
    assert desktop_lease.acquire_desktop("waiter", now=104)["ok"] is True

    historic = [
        {"role": "user", "content": "Use the shared desktop."},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "desktop-1", "type": "function",
            "function": {"name": "computer_use", "arguments": "{}"},
        }]},
        make_tool_result_message("computer_use", json.dumps(parked), "desktop-1"),
        {"role": "assistant", "content": "Parked for the host."},
    ]
    loop_agent.client.chat.completions.create.return_value = _response("Resumed final.")
    called = MagicMock(return_value=[])
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_trusted_hook", called, raising=False)

    result = loop_agent.run_conversation(
        "The desktop is available; resume.", conversation_history=historic)

    called.assert_called_once()
    assert result["final_response"] == "Resumed final."


def test_continuation_scaffold_never_reaches_append_only_store_or_user_intent(
    loop_agent, monkeypatch, tmp_path,
):
    """An early proposal flushed by a later tool round remains wholly ephemeral."""
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        loop_agent.session_id = "continuation-store"
        seed_session(store, loop_agent.session_id, "cli")
        loop_agent._session_db = loop_agent.persistence = store
        loop_agent._session_db_created = True
        loop_agent._last_flushed_db_idx = 0
        loop_agent._persist_session = AIAgent._persist_session.__get__(loop_agent, AIAgent)
        loop_agent.client.chat.completions.create.side_effect = [
            _response("Early proposal must not persist."),
            _response(tool_call=_tool_call(1)),
            _response("Final after tool."),
        ]

        def execute(message, messages, _task_id, api_call_count=0):
            call = message.tool_calls[0]
            messages.append(make_tool_result_message(
                "fixture_receipt", '{"ok": true}', call.id))

        loop_agent._execute_tool_calls = execute
        decisions = iter([[{
            "action": "continue",
            "message": "[SYNTHETIC COMPLETION CONTINUATION] continue with a tool.",
        }], []])
        monkeypatch.setattr(
            "hermes_cli.lifecycle.invoke_trusted_hook",
            lambda *_args, **_kwargs: next(decisions), raising=False)

        result = loop_agent.run_conversation("Use a tool before finishing.")
        persisted = transcript_rows(store, loop_agent.session_id)
    finally:
        store.close()

    durable_text = "\n".join(str(row.get("content") or "") for row in persisted)
    assert "Early proposal must not persist" not in durable_text
    assert "SYNTHETIC COMPLETION CONTINUATION" not in durable_text
    assert result["final_response"] == "Final after tool."

    from agent.compaction.conversation_compression import _is_real_user_message  # moved upstream
    assert not _is_real_user_message({
        "role": "user",
        "content": "[SYNTHETIC COMPLETION CONTINUATION] continue with a tool.",
        "_pre_stop_completion_scaffold": True,
    })


def test_global_iteration_cap_wins_over_continue(loop_agent, monkeypatch):
    loop_agent.max_iterations = 1
    loop_agent.client.chat.completions.create.return_value = _response("Synthetic capped proposal.")
    monkeypatch.setattr(
        "hermes_cli.lifecycle.invoke_trusted_hook",
        lambda *_args, **_kwargs: [{
            "action": "continue",
            "message": "[SYNTHETIC COMPLETION CONTINUATION] bounded nudge",
        }],
        raising=False,
    )

    result = loop_agent.run_conversation("Synthetic fixture request.")

    # The existing one-call budget grace may request a summary, but the hook cannot
    # reopen the loop beyond that global boundary.
    assert loop_agent.client.chat.completions.create.call_count == 2
    assert result["completed"] is False
    assert result["turn_exit_reason"].startswith("max_iterations_reached")
