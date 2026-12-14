"""Recognized reports stay status-only when original-hook IDs are incomplete."""

import contextvars
import json

import pytest
from test_integration import service as service
from test_manual_replies import waiting
from test_report_reply_denial import registered

from hermes_agent_sync import manual_input


@pytest.mark.parametrize("dispatch", ["native-middleware", "direct-service"])
@pytest.mark.parametrize("action", ["check", "cancel"])
def test_missing_report_ids_remain_denied_after_executor_hop(
    service, monkeypatch, dispatch, action
):
    svc, pid, home, llm = waiting(service)
    hooks, middleware, tools, _ = registered(svc, monkeypatch)
    hooks["pre_llm_call"](
        user_message='[Cronjob "Profile Sync" output — scheduled job, not the user.]',
        session_id="",
        turn_id="",
        task_id="",
    )
    before, calls = svc._load(), len(llm.calls)
    args = {"action": action, "pending_id": pid}
    if dispatch == "native-middleware":
        response = contextvars.Context().run(
            middleware["tool_execution"],
            tool_name="profile_sync",
            args=args,
            next_call=tools["profile_sync"],
            session_id="session-1",
            turn_id="report-turn",
            task_id="report-task",
        )
    else:
        response = contextvars.Context().run(svc.tool, args)
    assert json.loads(response)["status"] == "error", response
    assert svc._load() == before
    assert len(llm.calls) == calls
    assert (
        json.loads(contextvars.Context().run(svc.tool, {"action": "status"}))["status"] != "error"
    )

    # A new valid original operator turn, not the absence of report metadata,
    # restores ordinary native workflow access for that specific turn.
    hooks["pre_llm_call"](
        user_message="Cancel the pending synchronization question.",
        session_id="session-1",
        turn_id="operator-turn",
        task_id="operator-task",
    )
    result = contextvars.Context().run(
        middleware["tool_execution"],
        tool_name="profile_sync",
        args={"action": "cancel", "pending_id": pid},
        next_call=tools["profile_sync"],
        session_id="session-1",
        turn_id="operator-turn",
        task_id="operator-task",
    )
    assert json.loads(result)["status"] == "cancelled", result


def test_missing_report_ids_revoke_earlier_operator_contexts(service, monkeypatch):
    svc, pid, home, llm = waiting(service)
    hooks, middleware, tools, _ = registered(svc, monkeypatch)
    manual_input.observe_turn(
        home,
        user_message="Inspect the pending sync question.",
        session_id="session-1",
        turn_id="earlier-operator-turn",
        task_id="earlier-operator-task",
    )
    copied = contextvars.copy_context()
    hooks["pre_llm_call"](
        user_message="[PROFILE_SYNC_SCHEDULED_REPORT_V1]\nReport only",
        session_id="session-1",
        turn_id="",
        task_id="",
    )
    before, calls = svc._load(), len(llm.calls)
    for context in (copied, contextvars.Context()):
        result = context.run(
            middleware["tool_execution"],
            tool_name="profile_sync",
            args={"action": "cancel", "pending_id": pid},
            next_call=tools["profile_sync"],
            session_id="session-1",
            turn_id="earlier-operator-turn",
            task_id="earlier-operator-task",
        )
        assert json.loads(result)["status"] == "error", result
        assert svc._load() == before
        assert len(llm.calls) == calls


def test_unknown_report_denial_does_not_spread_to_another_profile(service):
    svc, _, home, _ = waiting(service)
    other = home.parent / "other-profile"
    manual_input.observe_turn(
        other,
        user_message="Ordinary operator request.",
        session_id="another-session",
        turn_id="another-turn",
        task_id="another-task",
    )
    svc.capture_reply(
        user_message="[PROFILE_SYNC_SCHEDULED_REPORT_V1]\nReport only",
        session_id="",
        turn_id="",
        task_id="",
    )
    effects = []
    result = contextvars.Context().run(
        manual_input.tool_execution,
        home=other,
        tool_name="profile_sync",
        args={"action": "check"},
        next_call=lambda args: effects.append(args) or "other profile allowed",
        session_id="another-session",
        turn_id="another-turn",
        task_id="another-task",
    )
    assert result == "other profile allowed"
    assert effects == [{"action": "check"}]


@pytest.mark.parametrize("action", ["check", "cancel"])
@pytest.mark.parametrize("missing_field", ["session_id", "turn_id", "task_id"])
@pytest.mark.parametrize("bad_value", ["", None, 0])
def test_identified_report_cannot_lose_origin_on_execution(
    service, monkeypatch, action, missing_field, bad_value
):
    svc, pid, home, llm = waiting(service)
    hooks, middleware, tools, _ = registered(svc, monkeypatch)
    ids = dict(session_id="session-1", turn_id="report-turn", task_id="report-task")
    hooks["pre_llm_call"](user_message="[PROFILE_SYNC_SCHEDULED_REPORT_V1]\nReport only", **ids)
    ids[missing_field] = bad_value
    before, calls = svc._load(), len(llm.calls)
    result = contextvars.Context().run(
        middleware["tool_execution"],
        tool_name="profile_sync",
        args={"action": action, "pending_id": pid},
        next_call=tools["profile_sync"],
        **ids,
    )
    assert json.loads(result)["status"] == "error", result
    assert svc._load() == before
    assert len(llm.calls) == calls


@pytest.mark.parametrize("action", ["check", "cancel"])
def test_report_cannot_rebind_to_unobserved_native_ids(service, monkeypatch, action):
    svc, pid, home, llm = waiting(service)
    hooks, middleware, tools, _ = registered(svc, monkeypatch)
    hooks["pre_llm_call"](
        user_message="[PROFILE_SYNC_SCHEDULED_REPORT_V1]\nReport only",
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    before, calls = svc._load(), len(llm.calls)
    result = contextvars.Context().run(
        middleware["tool_execution"],
        tool_name="profile_sync",
        args={"action": action, "pending_id": pid},
        next_call=tools["profile_sync"],
        session_id="unobserved-session",
        turn_id="unobserved-turn",
        task_id="unobserved-task",
    )
    assert json.loads(result)["status"] == "error", result
    assert svc._load() == before
    assert len(llm.calls) == calls


def test_new_native_operator_command_does_not_need_a_preceding_model_turn(service, monkeypatch):
    svc, pid, _, _ = waiting(service)
    hooks, _, _, commands = registered(svc, monkeypatch)
    hooks["pre_llm_call"](
        user_message="[PROFILE_SYNC_SCHEDULED_REPORT_V1]\nReport only",
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    # The native operator command dispatcher is a separate trusted input path;
    # unlike a model tool invocation, it runs before any pre_llm_call hook.
    result = contextvars.Context().run(commands["profile-sync"], f"cancel {pid}")
    assert json.loads(result)["status"] == "cancelled", result
