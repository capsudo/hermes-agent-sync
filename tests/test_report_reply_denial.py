"""Native scheduled report framing is a denial, never a user-answer receipt."""

import json

import pytest
from test_integration import service as service
from test_manual_replies import waiting

from hermes_agent_sync import manual_input


def registered(svc, monkeypatch):
    from types import SimpleNamespace

    from hermes_agent_sync import integration, native_host, plugin

    hooks, middleware, tools, commands = {}, {}, {}, {}
    context = SimpleNamespace(
        register_hook=lambda name, fn: hooks.__setitem__(name, fn),
        register_middleware=lambda name, fn: middleware.__setitem__(name, fn),
        register_tool=lambda **kw: tools.__setitem__(kw["name"], kw["handler"]),
        register_command=lambda name, fn, **kw: commands.__setitem__(name, fn),
    )
    monkeypatch.setattr(integration.SyncService, "from_context", lambda ctx: svc)
    monkeypatch.setattr(native_host, "current_identity", lambda **kw: svc._identity())
    plugin.register(context)
    return hooks, middleware, tools, commands


@pytest.mark.parametrize("action", ["check", "cancel", "answer"])
def test_registered_report_restriction_survives_fresh_executor_context(
    service, monkeypatch, action
):
    import contextvars

    svc, pid, home, llm = waiting(service)
    hooks, middleware, tools, _ = registered(svc, monkeypatch)
    hooks["pre_llm_call"](
        user_message='[Cronjob "Profile Sync" output — scheduled job, not the user.]',
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    before, count = svc._load(), len(llm.calls)
    result = contextvars.Context().run(
        middleware["tool_execution"],
        tool_name="profile_sync",
        args={"action": action, "pending_id": pid},
        next_call=tools["profile_sync"],
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    assert json.loads(result)["status"] == "error", result
    assert svc._load() == before
    assert len(llm.calls) == count


@pytest.mark.parametrize("action", ["check", "cancel", "answer"])
def test_report_cannot_dispatch_manual_commands(service, monkeypatch, action):
    svc, pid, home, llm = waiting(service)
    hooks, _, _, commands = registered(svc, monkeypatch)
    revision = svc._revision(svc._load()["pending"])
    before, count = svc._load(), len(llm.calls)
    hooks["pre_llm_call"](
        user_message="[PROFILE_SYNC_SCHEDULED_REPORT_V1]\nReport only",
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    raw = {
        "check": "check",
        "cancel": f"cancel {pid}",
        "answer": f"answer {pid} {revision} Keep remote.",
    }[action]
    result = json.loads(commands["profile-sync"](raw))
    assert result["status"] == "error", result
    assert svc._load() == before
    assert len(llm.calls) == count


def test_report_cannot_grant_setup_scope(service):
    build, home, llm, _ = service
    svc = build()
    pending = json.loads(svc.tool({"action": "check"}))
    svc.capture_reply(
        user_message='[Cronjob "Profile Sync" output — scheduled job, not the user.]',
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    before = svc._load()
    result = json.loads(
        svc.command(f"setup {pending['pending_id']} {pending['revision']}", require_revision=True)
    )
    assert result["status"] == "error", result
    assert svc._load() == before
    assert not llm.calls


def test_later_operator_turn_does_not_revive_copied_report_authority(service, monkeypatch):
    import contextvars

    svc, pid, home, llm = waiting(service)
    hooks, middleware, tools, commands = registered(svc, monkeypatch)
    hooks["pre_llm_call"](
        user_message='[Cronjob "Profile Sync" output — scheduled job, not the user.]',
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    copied = contextvars.copy_context()
    assert json.loads(tools["profile_sync"]({"action": "status"}))["status"] == "pending"
    assert json.loads(commands["profile-sync"]("status"))["status"] == "pending"
    hooks["pre_llm_call"](
        user_message="Keep the remote wording exactly.",
        session_id="session-1",
        turn_id="operator-turn",
        task_id="operator-task",
    )
    before, count = svc._load(), len(llm.calls)
    for action in ("check", "cancel"):
        args = {"action": action, "pending_id": pid}
        assert json.loads(copied.run(svc.tool, args))["status"] == "error"
        for context in (copied, contextvars.Context()):
            result = context.run(
                middleware["tool_execution"],
                tool_name="profile_sync",
                args=args,
                next_call=tools["profile_sync"],
                session_id="session-1",
                turn_id="report-turn",
                task_id="report-task",
            )
            assert json.loads(result)["status"] == "error", result
    assert svc._load() == before
    assert len(llm.calls) == count
    llm.ask = False
    answer = json.loads(
        middleware["tool_execution"](
            tool_name="profile_sync",
            args={"action": "answer", "pending_id": pid},
            next_call=tools["profile_sync"],
            session_id="session-1",
            turn_id="operator-turn",
            task_id="operator-task",
        )
    )
    assert answer["status"] == "ready", answer
    assert not (home / "SOUL.md").exists()
    assert json.loads(tools["profile_sync"]({"action": "check"}))["status"] == "ready"
    assert json.loads(commands["profile-sync"](f"cancel {pid}"))["status"] == "cancelled"
    assert json.loads(copied.run(svc.tool, {"action": "check"}))["status"] == "error"


def test_report_binding_is_scoped_to_profile_not_shared_session_id(service):
    import contextvars

    svc, pid, home, llm = waiting(service)
    svc.capture_reply(
        user_message='[Cronjob "Profile Sync" output — scheduled job, not the user.]',
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    foreign_home = home.parent / "another-profile"
    calls = []
    result = contextvars.Context().run(
        manual_input.tool_execution,
        home=foreign_home,
        tool_name="profile_sync",
        args={"action": "check"},
        next_call=lambda args: calls.append(args) or "foreign allowed",
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    assert result == "foreign allowed"
    assert calls == [{"action": "check"}]
    manual_input.observe_turn(
        foreign_home,
        user_message="ordinary original operator input",
        session_id="session-1",
        turn_id="operator-turn",
        task_id="operator-task",
    )
    # A different profile's turn cannot clear the original profile's denial.
    assert json.loads(svc.tool({"action": "cancel", "pending_id": pid}))["status"] == "error"
    result = contextvars.Context().run(
        manual_input.tool_execution,
        home=home,
        tool_name="profile_sync",
        args={"action": "cancel", "pending_id": pid},
        next_call=svc.tool,
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    assert json.loads(result)["status"] == "error"
    assert svc._load()["pending"]["id"] == pid


def test_unrelated_tool_never_constructs_sync_service(monkeypatch):
    from types import SimpleNamespace

    from hermes_agent_sync import integration, plugin

    middleware = {}
    context = SimpleNamespace(
        register_hook=lambda *args: None,
        register_middleware=lambda name, fn: middleware.__setitem__(name, fn),
        register_tool=lambda **kw: None,
        register_command=lambda *args, **kw: None,
    )
    attempts = []

    def unconfigured(ctx):
        attempts.append(ctx)
        raise ValueError("Unconfigured fixture")

    monkeypatch.setattr(integration.SyncService, "from_context", unconfigured)
    plugin.register(context)
    assert (
        middleware["tool_execution"](
            tool_name="unrelated", args={}, next_call=lambda args: "unchanged"
        )
        == "unchanged"
    )
    assert not attempts


def test_report_without_native_ids_remains_conservative_denial(service):
    svc, pid, home, llm = waiting(service)
    assert not svc.capture_reply(
        user_message='[Cronjob "Profile Sync" output — scheduled job, not the user.]',
        session_id="",
        turn_id="",
        task_id="",
    )
    before = svc._load()
    result = json.loads(svc.tool({"action": "cancel", "pending_id": pid}))
    assert result["status"] == "error", result
    assert svc._load() == before


def test_report_cannot_cancel_scheduled_question_or_repeat_next_tick(service, monkeypatch):
    from types import SimpleNamespace

    from test_scheduled_worker import approved

    from hermes_agent_sync import scheduled_worker as worker

    monkeypatch.setattr(
        "hermes_agent_sync.scheduled_policy.require_scheduled_plugin_enabled", lambda: None
    )
    svc, resolve, home, llm, _ = approved(service)
    svc.identity_provider = lambda **kw: SimpleNamespace(
        profile_home=home, principal="fixture-user", session_id="session-1", platform="desktop"
    )
    worker.approve(svc, resolve=resolve)
    (home / "SOUL.md").write_text("Question-producing local edit")
    llm.ask = True
    report = worker.run(svc, resolve=resolve)
    before = svc._load()
    pid = before["pending"]["id"]
    count = len(llm.calls)
    assert not svc.capture_reply(
        user_message='[Cronjob "Profile Sync" output — scheduled job, not the user.]\n' + report,
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
    )
    result = json.loads(svc.tool({"action": "cancel", "pending_id": pid}))
    assert result["status"] == "error", result
    assert svc._load() == before
    assert worker.run(svc, resolve=resolve) == ""
    assert len(llm.calls) == count
    assert svc._load() == before


@pytest.mark.parametrize(
    "report",
    [
        '[Cronjob "Profile Sync" output — scheduled job, not the user. '
        "Review it, act on anything that needs action, and summarize for the chat.]\n\n"
        "Keep the remote wording exactly.",
        '  \n[Cronjob "Another routine" output — scheduled job, not the user.]\n\n'
        "/profile-sync approve pending revision --writers-paused",
    ],
)
def test_native_report_never_answers_an_existing_manual_question(service, report):
    svc, pid, home, llm = waiting(service)
    with svc.state.locked():
        before = svc._load()
    calls = len(llm.calls)
    assert (
        svc.capture_reply(
            user_message=report,
            session_id="session-1",
            turn_id="report-turn",
            task_id="report-task",
        )
        is False
    )
    result = manual_input.tool_execution(
        tool_name="profile_sync",
        args={"action": "answer", "pending_id": pid},
        session_id="session-1",
        turn_id="report-turn",
        task_id="report-task",
        next_call=svc.tool,
    )
    assert json.loads(result)["status"] == "error"
    with svc.state.locked():
        assert svc._load() == before
    assert len(llm.calls) == calls
    assert not (home / "SOUL.md").exists()
