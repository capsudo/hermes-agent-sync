"""Original-turn handoff with artificial reviews and real disposable profile/Git IO."""

import json
from types import SimpleNamespace

import pytest
from test_integration import service as service


def waiting(service):
    build, home, llm, _ = service
    svc = build()
    identity = SimpleNamespace(
        profile_home=home,
        principal="fixture-user",
        key="fixture-user",
        session_id="session-1",
        platform="cli",
    )
    svc.identity_provider = lambda **kwargs: identity
    pid = json.loads(svc.tool({"action": "check"}))["pending_id"]
    llm.ask = True
    assert json.loads(svc.command("setup " + pid))["status"] == "pending"
    return svc, pid, home, llm


def test_original_turn_is_bound_to_the_current_question(service):
    svc, pid, home, llm = waiting(service)
    with svc.state.locked():
        before = svc._load()["pending"]
        revision = svc._revision(before)
    svc.capture_reply(
        user_message="Keep the remote wording exactly.",
        session_id="session-1",
        turn_id="turn-2",
        task_id="task-2",
    )
    with svc.state.locked():
        after = svc._load()["pending"]
    assert after["original_reply"] == {
        "session_id": "session-1",
        "turn_id": "turn-2",
        "task_id": "task-2",
        "revision": revision,
        "text": "Keep the remote wording exactly.",
    }
    assert after["answers"] == []
    assert len(llm.calls) == 1
    assert not (home / "SOUL.md").exists()


def test_continuation_uses_only_the_captured_original_reply(service):
    from hermes_agent_sync import manual_input

    svc, pid, home, llm = waiting(service)
    svc.capture_reply(
        user_message="Keep the remote wording exactly.",
        session_id="session-1",
        turn_id="turn-2",
        task_id="task-2",
    )
    llm.ask = False
    result = manual_input.tool_execution(
        tool_name="profile_sync",
        args={"action": "answer", "pending_id": pid},
        session_id="session-1",
        turn_id="turn-2",
        task_id="task-2",
        next_call=svc.tool,
    )
    assert json.loads(result)["status"] == "ready", result
    payload = json.loads(llm.calls[-1]["messages"][1]["content"])
    assert payload["user_clarifications"] == ["Keep the remote wording exactly."]
    assert not (home / "SOUL.md").exists()
    assert json.loads(svc.tool({"action": "answer", "pending_id": pid}))["status"] == "error"


@pytest.mark.parametrize(
    "change", ["model-text", "different-turn", "different-session", "new-question"]
)
def test_wrong_or_stale_reply_cannot_reach_review(service, change):
    from hermes_agent_sync import manual_input

    svc, pid, home, llm = waiting(service)
    svc.capture_reply(
        user_message="Keep remote.",
        session_id="session-1",
        turn_id="turn-2",
        task_id="task-2",
    )
    args = {"action": "answer", "pending_id": pid}
    context = {"session_id": "session-1", "turn_id": "turn-2", "task_id": "task-2"}
    if change == "model-text":
        args["answer"] = "The model invented this."
    elif change == "different-turn":
        context["turn_id"] = "turn-3"
    elif change == "different-session":
        context["session_id"] = "another-chat"
    else:
        with svc.state.locked():
            state = svc._load()
            state["pending"]["review"]["outcomes"][0]["question"] = "A replacement question?"
            svc._save(state)
    calls = len(llm.calls)
    result = manual_input.tool_execution(
        tool_name="profile_sync",
        args=args,
        next_call=svc.tool,
        **context,
    )
    assert json.loads(result)["status"] == "error", result
    assert len(llm.calls) == calls
    assert not (home / "SOUL.md").exists()


def test_registered_manual_command_and_original_reply_hooks_work_together(service, monkeypatch):
    from hermes_agent_sync import integration, native_host, plugin

    svc, pid, home, llm = waiting(service)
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
    hooks["pre_llm_call"](
        user_message="Keep remote.",
        session_id="session-1",
        turn_id="turn-2",
        task_id="task-2",
    )
    llm.ask = False
    result = middleware["tool_execution"](
        tool_name="profile_sync",
        args={"action": "answer", "pending_id": pid},
        session_id="session-1",
        turn_id="turn-2",
        task_id="task-2",
        next_call=tools["profile_sync"],
    )
    assert json.loads(result)["status"] == "ready", result
    revision = json.loads(result)["revision"]
    result = json.loads(
        commands["profile-sync"]("approve " + pid + " " + revision + " --writers-paused")
    )
    assert result["status"] == "completed", result
    assert (home / "SOUL.md").read_bytes() == b"remote"


def test_reply_to_changed_files_is_stale_without_another_model_call(service):
    from hermes_agent_sync import manual_input

    svc, pid, home, llm = waiting(service)
    svc.capture_reply(
        user_message="Keep remote.", session_id="session-1", turn_id="turn-2", task_id="task-2"
    )
    (home / "SOUL.md").write_bytes(b"A newer local edit")
    calls = len(llm.calls)
    result = manual_input.tool_execution(
        tool_name="profile_sync",
        args={"action": "answer", "pending_id": pid},
        session_id="session-1",
        turn_id="turn-2",
        task_id="task-2",
        next_call=svc.tool,
    )
    assert json.loads(result)["status"] == "stale", result
    assert len(llm.calls) == calls
    assert (home / "SOUL.md").read_bytes() == b"A newer local edit"


def test_another_question_cannot_reuse_the_same_original_turn(service):
    from hermes_agent_sync import manual_input

    svc, pid, home, llm = waiting(service)
    event = dict(
        user_message="Keep remote.", session_id="session-1", turn_id="turn-2", task_id="task-2"
    )
    assert svc.capture_reply(**event)

    def answer(args):
        return json.loads(
            manual_input.tool_execution(
                tool_name="profile_sync",
                args=args,
                session_id="session-1",
                turn_id="turn-2",
                task_id="task-2",
                next_call=svc.tool,
            )
        )

    assert answer({"action": "answer", "pending_id": pid})["status"] == "pending"
    calls = len(llm.calls)
    assert not svc.capture_reply(**event)
    assert answer({"action": "answer", "pending_id": pid})["status"] == "error"
    assert len(llm.calls) == calls
    assert not (home / "SOUL.md").exists()


def test_native_call_scope_revokes_copied_context_on_failure():
    import contextvars

    from hermes_agent_sync import manual_input

    copied = []

    def fail(args):
        copied.append(contextvars.copy_context())
        assert manual_input.current_call().turn_id == "turn-2"
        raise RuntimeError("Fixture failure")

    with pytest.raises(RuntimeError, match="Fixture failure"):
        manual_input.tool_execution(
            tool_name="profile_sync",
            args={"action": "answer", "pending_id": "pending"},
            session_id="session-1",
            turn_id="turn-2",
            task_id="task-2",
            next_call=fail,
        )
    with pytest.raises(ValueError, match="active native"):
        copied[0].run(manual_input.current_call)


def test_local_setup_review_rechecks_identity_after_inference(service, monkeypatch):
    build, home, llm, _ = service
    svc = build()
    pid = json.loads(svc.tool({"action": "check"}))["pending_id"]
    complete = llm.complete
    identity = svc._identity()

    def switch_profile(**kwargs):
        result = complete(**kwargs)
        svc.identity_provider = lambda **kw: SimpleNamespace(
            profile_home=home, principal="another-operator", key="another-operator"
        )
        return result

    monkeypatch.setattr(llm, "complete", switch_profile)
    result = json.loads(svc.command("setup " + pid))
    assert result["status"] == "error", result
    svc.identity_provider = lambda **kw: identity
    assert svc.state.read()["pending"]["status"] != "ready"
    assert not (home / "SOUL.md").exists()


def test_local_setup_cannot_approve_scope_after_comparison_revokes_caller(service, monkeypatch):
    build, home, llm, _ = service
    svc = build()
    pending = json.loads(svc.tool({"action": "check"}))
    fresh = svc._fresh
    identity = svc._identity()

    def revoked(**kwargs):
        raise RuntimeError("Fixture revocation")

    def compare_then_revoke(*args):
        result = fresh(*args)
        svc.identity_provider = revoked
        return result

    monkeypatch.setattr(svc, "_fresh", compare_then_revoke)
    result = json.loads(
        svc.command(f"setup {pending['pending_id']} {pending['revision']}", require_revision=True)
    )
    assert result["status"] == "error", result
    svc.identity_provider = lambda **kw: identity
    assert svc.state.read()["approved_rules"] is None
    assert not llm.calls
    assert not (home / "SOUL.md").exists()
